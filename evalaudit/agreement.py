"""Do your graders agree with each other?

The question underneath every human-graded eval, and the one most reports
skip. A model comparison built on ratings the graders themselves do not
reproduce is measuring the rubric, not the model.

Krippendorff's alpha is the measure here because real grading is never fully
crossed. Graders miss items, join late, quit halfway. Alpha handles that.
Cohen's kappa needs exactly two raters who both graded everything, and
Fleiss' kappa needs a fixed number of raters per item. Both are here because
people ask for them by name.
"""

from __future__ import annotations

import numbers
from functools import cached_property
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy import sparse as _sparse

from ._types import (
    _MIN_USABLE_SHARE,
    AgreementResult,
    InsufficientDataError,
    KappaResult,
    _as_labels,
    _check_confidence,
    _check_n_boot,
    _check_seed,
    _check_unique_columns,
    _plain_label,
    _plural,
)
from .scores import _RESAMPLED_ULPS, _rounding_tolerance
from ._types import (
    _a_kind,
    _check_same_order,
    _held_label,
    _is_narrow,
    _same_scores,
)

__all__ = ["rater_agreement", "cohens_kappa", "fleiss_kappa"]

_LEVELS = {"nominal", "ordinal", "interval"}
_COLUMNS = ("item_id", "rater_id", "rating")

# The four reasons a leave-one-out alpha comes back undefined. They call for
# different responses, so they get different sentences. "Only one rater
# left" means there is nobody to compare. "No item left with two or more
# ratings" means the design fell apart without that rater. "The remaining
# raters agreed everywhere" means it did not, and they agreed. One item left
# means it held together and there is still not enough to measure.
_NOTE_SINGLE_RATER = "only one rater left, nothing to compare"
_NOTE_NO_OVERLAP = "no item left with two or more ratings"
_NOTE_NO_VARIANCE = "remaining raters agreed everywhere, so alpha has no denominator"
_NOTE_ONE_ITEM = "only one item left with two or more ratings"

# Ceiling on the working arrays one block of the bootstrap allocates, in
# floats. The resample loop runs in blocks sized to fit under it. Blocks are
# not resamples. Every resample inside a block is still computed in one pass.
# A block holds a few arrays at once, so the peak is a small multiple of it.
_BLOCK_BUDGET = 4_000_000

# With at most this many distinct values, such as labels or a short scale,
# the bootstrap reads the full table of items by values, as long as the
# table fits in one block's budget.
_FEW_VALUES = 16


def rater_agreement(
    ratings: pd.DataFrame,
    level: str = "nominal",
    confidence: float = 0.95,
    bootstrap_ci: bool = True,
    n_boot: int = 1000,
    seed: Optional[int] = None,
) -> AgreementResult:
    """Krippendorff's alpha on long-format ratings.

    Parameters
    ----------
    ratings
        A frame with ``item_id``, ``rater_id`` and ``rating``. One row per
        rating given. Items nobody graded twice are kept in ``n_items`` and
        excluded from alpha, since they carry no information about
        agreement. Rows with a missing rating (None, NaN or pd.NA) are
        dropped before anything is counted, ids included. A frame whose
        every rating is missing is refused, and the message says so. On the
        rows that remain, a missing or empty-string ``item_id`` or ``rater_id`` is
        refused, and so is a column that mixes string ids with other ids,
        since rater "1" and rater 1 would silently become two raters. So is
        one that mixes booleans with numbers, since Python counts True and 1
        as equal and the two would silently become one. Two rows for one
        rater on one item are refused. Ragged and incomplete designs are
        fine. The frame's index is ignored and the frame is not changed.
    level
        ``"nominal"`` for unordered labels, where any two different ratings
        disagree equally. ``"ordinal"`` for ranked categories, where the
        distance between two ratings depends on how many ratings fell
        between them. ``"interval"`` for scales where the numbers mean
        something, and 1 against 5 is four times the disagreement of 1
        against 2. Pick the one that matches the rubric. A 1-5 quality scale
        is usually ordinal, and calling it nominal throws away the fact that
        adjacent grades are nearly the same judgement.

        At the nominal level labels are compared exactly as given. Strings
        are never read as numbers, trimmed or normalised, so "1", "01",
        "1.0" and " 1" are four labels. Numbers equal in value, such as 1
        and 1.0, are one label. A column that mixes strings with other
        values, or booleans with numbers, is refused, because "1" against 1
        cannot be settled without guessing. At the ordinal and interval
        levels every rating must read as a number, and numeric strings are
        converted. An empty-string rating is refused at every level. Use
        None or NaN for a missing rating.
    confidence
        Nominal coverage of the bootstrap interval, default 0.95.
    bootstrap_ci
        Set False to skip the interval. Then ``ci_low`` and ``ci_high`` are
        NaN. With or without it, the summary lists alpha with each rater
        left out and names no rater.
    n_boot
        Bootstrap resamples, a whole number of at least 1. It is checked
        only when ``bootstrap_ci`` is True. The interval resamples the items
        graded more than once, not every item in the frame. Items graded
        once contribute nothing to alpha and nothing to its sampling error,
        so resampling them would let the double-grading rate, a scheduling
        decision, leak into a statistic about raters.
    seed
        Seeds the bootstrap. Set it in anything you publish. It takes
        None, a non-negative whole number, or a numpy SeedSequence or
        Generator. Anything else is refused, whether or not a bootstrap
        runs.

    Returns
    -------
    AgreementResult

    Notes
    -----
    Alpha comes back NaN in two cases and neither is perfect agreement.
    Fewer than two items graded twice cannot carry a reliability estimate,
    though the arithmetic will still return a value at that size, so the
    value is withheld. And when every rating that could be compared was
    the same value there is no disagreement to divide by. That second case
    is decided by counting the distinct values among the ratings that could
    be compared, never by testing a computed float against zero, so 0.1
    entered thirty times is undefined like 1 entered thirty times.

    The interval is withheld, with NaN bounds, when every item graded more
    than once carries the same ratings, whichever rater gave which. Every
    resample is then the same data, so it has the same alpha, and an
    interval of width zero would say nothing about sampling error.
    ``identical_items`` is True in that case. Perfect agreement on items
    that differ is a separate case. Every resample with a defined alpha
    then gives 1.0, and the interval is reported as 1.0 to 1.0.

    At the ordinal and interval levels, a rating that reads as infinite or
    NaN, such as inf or the string "nan", is refused. A float NaN or None
    is a missing rating and is dropped first. When every rating is missing,
    InsufficientDataError is raised, a ValueError that audit reports as a
    check it could not answer. An empty frame is a plain ValueError. Two
    ratings a floating-point rounding error apart, such as 0.1 + 0.2 and
    0.3, are one value there, by the rule score_ci uses, 4 units in the
    last place of the largest rating. Ratings given as float32 or float16
    are read as stored, as score_ci reads scores. Two equal stored values
    of one type are one rating, and two different ones are two ratings, so
    float16 tenths from 0 to 100 keep every distinct rating they hold. A
    wider number counts as a float32 or float16 rating when storing it in
    that type gives that rating. So a float32 0.7 and a float64 0.7 in a
    column that holds them as objects are one rating at every level. Two
    float64 ratings that both give one float32 rating that way are one
    rating too, such as 0.1 and 0.10000000149011612 beside a float32 0.1.
    That float32 rating has to be among the ratings alpha reads, those on
    items graded more than once, and without it the two float64 ratings
    are two ratings. A frame column built from a list that mixes
    np.float32 and float64 values is a float64 column, since pandas widens
    the float32 values. Its float32 0.7 is then 0.699999988, a rating apart
    from 0.7, so build such a column with dtype=object. An alpha within 64
    units in the last place of 1 of zero is reported as zero, since that is
    rounding in its arithmetic. Interval alpha does not depend on the
    unit, so ratings near 1e-200 or 1e200 give the alpha the same ratings
    near 1 give.

    The interval runs narrow on small samples. In
    ``examples/small_n_agreement_coverage_study.py``, two raters on two
    categories with a population alpha of 0.61, the 95% interval held the
    population alpha in 94% of samples at 80 and 120 items graded twice,
    93% at 40 to 60, 90% at 30 and 81% at 20, counting a sample with no
    interval as a miss. At 20 items 9% of samples had no interval, and the
    population alpha sat under the lower bound in 5.6% of them, where 2.5%
    is the target. At 10 items nearly half had no interval. So a lower
    bound from fewer than about 40 items reads as more reassuring than the
    data support.
    """
    if level not in _LEVELS:
        raise ValueError(f"level must be one of {sorted(_LEVELS)}, got {level!r}")
    confidence = _check_confidence(confidence)
    _check_seed(seed)
    if bootstrap_ci:
        n_boot = _check_n_boot(n_boot)

    data = _clean(ratings)
    # every rated row, solo items included, has to be a valid rating at this
    # level, even though only the pairable ones reach alpha
    _coded_values(data, level)
    n_items = int(data["item_id"].nunique())
    n_raters = int(data["rater_id"].nunique())

    units = _Units.build(data, level)
    alpha = units.alpha()

    ci_low, ci_high, drawn, usable = _bootstrap(
        units, confidence, bootstrap_ci, n_boot, seed
    )

    return AgreementResult(
        alpha=alpha,
        ci_low=ci_low,
        ci_high=ci_high,
        n_items=n_items,
        n_raters=n_raters,
        n_overlapping_items=units.n_units,
        level=level,
        item_disagreement=units.item_table(),
        rater_dropout=_dropout_table(data, level, alpha),
        confidence=confidence,
        n_boot=drawn,
        n_boot_usable=usable,
        identical_items=units.identical_items,
        n_shared_labels=_shared_labels(data, level),
        text_labels=_has_text(data["rating"].to_numpy()),
    )


def _has_text(labels) -> bool:
    """True when any label is a string, so two spellings of one grade are
    possible. Numbers equal in value are one label, so they cannot be."""
    return "string" in _value_kinds(np.asarray(labels, dtype=object))


def _shared_labels(data: pd.DataFrame, level: str) -> int:
    """How many distinct labels two or more raters used, on the items graded
    more than once.

    Labels are compared the way alpha compares them at this level, so at
    ordinal and interval '1' and '01' are one label. At the nominal level a
    count of 0 means no item could get two matching ratings.
    """
    per_item = data.groupby("item_id", sort=False)["rating"].transform("size")
    pairable = data[(per_item >= 2).to_numpy()]
    if pairable.empty:
        return 0
    _, codes = _coded_values(pairable, level)
    raters, _ = pd.factorize(pairable["rater_id"], sort=False)
    # One row per (label, rater) that occurs, then raters per label.
    used = np.unique(np.column_stack([codes, raters]), axis=0)
    return int((np.bincount(used[:, 0]) >= 2).sum())


# --------------------------------------------------------------------------
# Input handling
# --------------------------------------------------------------------------

def _clean(ratings: pd.DataFrame) -> pd.DataFrame:
    """Validate, copy, and drop rows with no rating.

    The copy gets a fresh index, so a repeated or odd index on the caller's
    frame cannot reach anything downstream. Ids are checked on the rows that
    carry a rating. A blank row is not a rating, whatever its id cells hold.
    """
    if not isinstance(ratings, pd.DataFrame):
        raise ValueError("ratings must be a pandas DataFrame")

    missing = [c for c in _COLUMNS if c not in ratings.columns]
    if missing:
        raise ValueError(
            f"ratings is missing required column(s): {', '.join(missing)}. "
            f"Expected {', '.join(_COLUMNS)}."
        )
    _check_unique_columns(ratings, _COLUMNS, "ratings")

    data = ratings.loc[:, list(_COLUMNS)].copy()
    # A rating held in a 0-d array is read as the value it holds, and a
    # float32 or float16 rating keeps the type it was stored in.
    data["rating"] = _rating_column(_without_0d_arrays(data["rating"]))
    n_rows = len(data)
    data = data[data["rating"].notna().to_numpy()].reset_index(drop=True)
    if data.empty and n_rows:
        # Valid rows with too little in them, so audit can report the check
        # as unanswered and keep the rest of the report.
        raise InsufficientDataError(
            f"ratings must hold at least one rating, got {n_rows} "
            f"{_plural('row', n_rows)} and every rating is missing (None, NaN "
            f"or pd.NA). Rows with a missing rating are dropped before "
            f"anything is counted, so nothing is left to measure. Check that "
            f"the rating column holds the grades."
        )
    if data.empty:
        raise ValueError("ratings must not be empty")

    for column in ("item_id", "rater_id"):
        _check_ids(data[column], column)

    duplicated = data.duplicated(subset=["item_id", "rater_id"])
    if duplicated.any():
        first = data[duplicated].iloc[0]
        raise ValueError(
            f"ratings has duplicate rater/item pairs, starting with item "
            f"{_plain_label(first['item_id'])!r} rated twice by "
            f"{_plain_label(first['rater_id'])!r}. "
            f"Two rows for one rater on one item double-count that opinion "
            f"and push alpha up. Aggregate them first."
        )
    return data


def _rating_column(ratings: pd.Series) -> pd.Series:
    """Ratings with float32 and float16 ones kept in their own type.

    A pandas Float32 column, or a categorical column with float32
    categories, becomes a float32 column with NaN for a missing rating, so
    the rules for narrow ratings can tell what each was stored as. Any
    other column comes back as it is.
    """
    held = getattr(ratings.dtype, "numpy_dtype", ratings.dtype)
    if isinstance(ratings.dtype, pd.CategoricalDtype):
        held = ratings.dtype.categories.dtype
    if not _is_narrow(held) or ratings.dtype == held:
        return ratings
    return pd.Series(
        ratings.to_numpy(dtype=held, na_value=np.nan),
        index=ratings.index, name=ratings.name,
    )


def _without_0d_arrays(ratings: pd.Series) -> pd.Series:
    """Ratings with each one held in a 0-d array replaced by its value.

    ``_held_label`` reads them, the rule ``cohens_kappa`` has. A numpy array
    cannot be hashed, so the nominal level could not count one.
    """
    if ratings.dtype != object:
        return ratings
    if not any(issubclass(k, np.ndarray) for k in set(map(type, ratings))):
        return ratings
    held = np.empty(len(ratings), dtype=object)
    held[:] = [_held_label(value) for value in ratings]
    return pd.Series(held, index=ratings.index, dtype=object)


def _check_ids(ids: pd.Series, column: str) -> None:
    """Refuse ids that cannot say which rater or which item a row is.

    A missing id used to be dropped from alpha by groupby and still counted
    in n_raters and the dropout table. An empty string is a blank cell. A
    column that mixes strings with other ids turns rater "1" and rater 1
    into two raters without a word. One that mixes booleans with numbers
    turned rater True and rater 1 into one. An id that cannot be a key, such
    as a list, raised "TypeError: unhashable type: 'list'" from inside
    pandas.
    """
    values = ids.to_numpy()
    missing = np.asarray(pd.isna(values), dtype=bool)
    if missing.any():
        count = int(missing.sum())
        raise ValueError(
            f"{column} must not be missing, got {count} "
            f"{_plural('row', count)} with None, NaN or pd.NA. Fill in the "
            f"{column} on those rows or drop them."
        )
    _check_keys(values, column)
    kinds = _value_kinds(values)
    if "string" in kinds:
        empty = int(np.sum(values == ""))
        if empty:
            raise ValueError(
                f"{column} must not be an empty string, got '' in {empty} "
                f"{_plural('row', empty)}. Fill in the {column} on those rows "
                f"or drop them."
            )
    _refuse_mixed_ids(values, column)


def _refuse_mixed_ids(ids: np.ndarray, name: str, what: str = "the column",
                      noun: str = "id"):
    """Refuse ids that mix strings with other types, or booleans with
    numbers.

    Id 7 and id "7" are one thing to the person who wrote them and two to
    everything that groups by id. ``ids`` holds no missing ids. ``name`` is
    the column or argument and ``what`` is what the caller should convert.
    ``noun`` is what one value names, such as "output" for the option
    columns of position_bias.
    """
    kinds = _value_kinds(ids)
    if "string" in kinds and len(kinds) > 1:
        text, other = _first_string_and_other(kinds)
        raise ValueError(
            f"{name} must not mix strings with other types, got {text} and "
            f"{other}. Convert {what} to one type, so that the same {noun} "
            f"cannot end up as two different ones."
        )
    _refuse_true_beside_one(ids, name, what, noun)


def _refuse_true_beside_one(ids: np.ndarray, name: str, what: str,
                            noun: str) -> None:
    """Refuse ids that mix booleans with numbers.

    True equals 1 in Python and False equals 0, so everything that groups by
    id reads rater True and rater 1 as one rater. The arguments are those of
    ``_refuse_mixed_ids``. Columns that name the same things, such as the
    models and the winner of a comparison, are passed as one array.
    """
    mixed = _bool_and_number(ids)
    if mixed is not None:
        raise ValueError(
            f"{name} must not mix booleans with numbers, got "
            f"{_show(mixed[0])} and {_show(mixed[1])}. Convert {what} to one "
            f"type, because True and 1 are equal in Python, and so are False "
            f"and 0, so two different {noun}s could be read as one."
        )


def _check_keys(values: np.ndarray, column: str, noun: str = "id") -> None:
    """Refuse ids, or nominal ratings, that cannot be keys, such as lists.

    Every count here groups rows by id or by label, and grouping hashes each
    one. The types present are read first, at C speed. Only a column holding
    a type that cannot be hashed, or a tuple, which can hold one, is walked
    one value at a time.
    """
    if values.dtype != object:
        return
    kinds = set(map(type, values))
    if not any(k.__hash__ is None or issubclass(k, tuple) for k in kinds):
        return
    bad = np.fromiter(
        (not _hashable(v) for v in values), dtype=bool, count=values.size
    )
    if not bad.any():
        return
    first = values[int(np.flatnonzero(bad)[0])]
    count = int(bad.sum())
    kind = _a_kind(type(first).__name__)
    raise ValueError(
        f"{column} must hold {noun}s that can be compared and counted, such as "
        f"strings or numbers, got {kind} in {count} of "
        f"{values.size} {_plural('row', values.size)}, the first "
        f"{_closed(_quoted(first))} Convert each {noun} to a string or a "
        f"tuple first."
    )


def _hashable(value) -> bool:
    try:
        hash(value)
    except TypeError:
        return False
    return True


def _coded_values(data: pd.DataFrame, level: str):
    """Ratings as a value domain plus per-row codes. See ``_codes``."""
    return _codes(data["rating"].to_numpy(), level, "rating")


def _codes(raw, level: str, name: str = "rating", noun: str = "rating",
           place: str = "row"):
    """Ratings as a value domain plus per-row codes.

    Ordinal and interval need numbers, because both distances read the
    values as positions, so numeric strings are converted there and the
    domain is sorted. Values a floating-point rounding error apart are one
    value there, by the rule in ``_rounding_groups``, so 0.1 + 0.2 and 0.3
    cannot read as two grades. Nominal compares labels as given. Strings
    stay strings, numbers equal in value are one label, and a mix that
    cannot be settled without guessing is refused. The nominal domain is in
    order of first appearance, and its values are only positions.

    ``name`` is the argument named in a refusal. ``noun`` is what one value
    is called and ``place`` is where a refusal points the caller.
    rater_agreement keeps the defaults, a rating in a row of its frame.
    judge_validation passes "label" for both, since its labels come as two
    sequences.

    A float32 or float16 value is read as stored. Where numbers of
    different widths are mixed, each wider number that is the same score
    as a narrow value in ``raw`` becomes that value first, by the rule of
    ``_same_scores``, so float32 0.7 and a float64 0.7 are one label at
    every level.
    """
    raw = _same_scores(np.asarray(raw))
    kinds = _value_kinds(raw)
    if "string" in kinds:
        empty = int(np.sum(raw == ""))
        if empty:
            raise ValueError(
                f"{name} must not be an empty string, got '' in {empty} "
                f"{_plural(place, empty)}. Use None or NaN for a missing "
                f"{noun}, and it will be left out."
            )

    if level == "nominal":
        if "string" in kinds and len(kinds) > 1:
            text, other = _first_string_and_other(kinds)
            raise ValueError(
                f"{name} must not mix strings with other values at "
                f"level='nominal', got {text} and {other}. Convert them to "
                f"one type first, because a string and a number that look "
                f"alike cannot be matched without guessing."
            )
        mixed = _bool_and_number(raw)
        if mixed is not None:
            raise ValueError(
                f"{name} must not mix booleans with numbers at "
                f"level='nominal', got {_show(mixed[0])} and "
                f"{_show(mixed[1])}. Convert them to one type first, "
                f"because True and 1 cannot be matched without guessing."
            )
        _check_keys(raw, name, noun)
        codes, domain = pd.factorize(raw, sort=False)
        return np.arange(len(domain), dtype=float), np.asarray(codes)

    try:
        numeric = raw.astype(float)
    except (TypeError, ValueError):
        raise ValueError(
            f"level={level!r} needs numeric {noun}s, because the distance "
            f"between two {noun}s depends on their values. Map the labels "
            f"to numbers, or use level='nominal'."
        ) from None

    # inf used to rank as the top category at ordinal and to turn alpha and
    # both bounds into NaN at interval. A string such as "nan" gets past the
    # missing-rating filter, since it is a string, and converts to NaN here.
    off_scale = ~np.isfinite(numeric)
    if off_scale.any():
        count = int(off_scale.sum())
        reads = "reads" if count == 1 else "read"
        raise ValueError(
            f"{name} must be finite numbers at level={level!r}, got {count} "
            f"{_plural(noun, count)} that {reads} as infinite or NaN, the "
            f"first {_show(raw[np.argmax(off_scale)])}. An infinite or NaN "
            f"value is not a point on any rating scale. Fix or drop those "
            f"{place}s. Use None or NaN for a missing {noun}, and it will be "
            f"left out."
        )

    distinct = np.unique(numeric)
    group = _rounding_groups(distinct)
    # Empty when no item was graded twice, and alpha then reads as never
    # measurable.
    first = np.diff(group, prepend=-1) != 0
    return distinct[first], group[np.searchsorted(distinct, numeric)]


def _rounding_groups(values: np.ndarray) -> np.ndarray:
    """The group of each sorted distinct value, with rounding read as one
    value.

    The rule score_ci uses. A gap of at most 4 units in the last place of
    the largest value is floating-point rounding, so 0.1 + 0.2 and 0.3 are
    one rating. Ratings given as float32 or float16 reach here as stored,
    with every two that are one rating by ``_same_scores`` already one
    value, and this rule reads the rest. Values are grouped from the
    smallest up, and a value opens a new group when it
    sits more than that above the first value of the current group, so no
    group spans more than the tolerance. The group keeps its first value.
    Ordinal and interval only, since nominal labels are compared as given.
    """
    if values.size < 2:
        return np.arange(values.size)
    tolerance = _rounding_tolerance(values)
    if np.diff(values).min() > tolerance:
        return np.arange(values.size)
    # One pass, and only when two values sit within the tolerance.
    group = np.empty(values.size, dtype=np.intp)
    current, start = 0, values[0]
    for position, value in enumerate(values.tolist()):
        if value - start > tolerance:
            current, start = current + 1, value
        group[position] = current
    return group


# pandas names for a column with one kind of value in it. Anything else is
# looked at value by value.
_ONE_KIND = {
    "string": "string",
    "boolean": "bool",
    "integer": "number",
    "floating": "number",
    "mixed-integer-float": "number",
    "decimal": "number",
    "complex": "number",
}


def _value_kinds(values: np.ndarray) -> dict:
    """The first value of each kind present, in order of appearance.

    Kinds are "string", "bool", "number" and "other". A bool counts as a
    bool here, though Python also counts it as a number.
    """
    if len(values) == 0:
        return {}
    one = _ONE_KIND.get(pd.api.types.infer_dtype(values, skipna=False))
    if one is not None:
        return {one: values[0]}
    first = {}
    for value in values:
        if isinstance(value, str):
            kind = "string"
        elif isinstance(value, (bool, np.bool_)):
            kind = "bool"
        elif isinstance(value, numbers.Number):
            kind = "number"
        else:
            kind = "other"
        first.setdefault(kind, value)
        if len(first) == 4:
            break
    return first


def _bool_and_number(values: np.ndarray):
    """The first boolean and the first number among the values, or None when
    they do not hold both.

    A tuple is one value, and (True, "x") equals (1, "x"). So two tuples are
    returned when they are equal and one holds a boolean where the other
    holds a number. The one with the first boolean comes first. Tuples that
    are not equal never merge, whatever they hold. A frozenset is read the
    same way.
    """
    kinds = _value_kinds(values)
    if "bool" in kinds and "number" in kinds:
        return kinds["bool"], kinds["number"]
    if "other" not in kinds:
        return None
    held = {}
    for value in values:
        if not isinstance(value, (tuple, frozenset)) or not _hashable(value):
            continue
        first = held.setdefault(value, value)
        if first is value:
            continue
        holder = _boolean_holder(first, value)
        if holder is not None:
            return (first, value) if holder is first else (value, first)
    return None


def _boolean_holder(first, second):
    """Which of two equal values holds a boolean where the other holds a
    number, or None when they hold the same kinds throughout.

    Tuples are read part by part and the first part that differs decides.
    Equal frozensets can list their members in different orders, so each
    member of the first is read against the one equal to it in the second.
    """
    if isinstance(first, tuple):
        pairs = zip(first, second)
    elif isinstance(first, frozenset):
        equal = {member: member for member in second}
        pairs = ((member, equal[member]) for member in first)
    else:
        flags = [isinstance(v, (bool, np.bool_)) for v in (first, second)]
        if flags[0] == flags[1]:
            return None
        return first if flags[0] else second
    for one, other in pairs:
        holder = _boolean_holder(one, other)
        if holder is not None:
            return first if holder is one else second
    return None


def _first_string_and_other(kinds: dict):
    """One string and one non-string example, each with its type."""
    text = kinds["string"]
    other = next(v for k, v in kinds.items() if k != "string")
    return _show(text), _show(other)


# The longest a value from the caller's data is quoted in a refusal. A
# column of answer texts passed by mistake would otherwise put whole answers
# into an error log.
_LONGEST_QUOTE = 40


def _cut(text: str, longest: int = _LONGEST_QUOTE) -> str:
    """``text`` cut to _LONGEST_QUOTE characters, the last three of them
    dots, when it is longer than ``longest``."""
    if len(text) <= longest:
        return text
    return text[: _LONGEST_QUOTE - 3] + "..."


def _quoted(value) -> str:
    """A value as a refusal quotes it, cut to _LONGEST_QUOTE characters.

    A string is cut before its quote marks go on, so the marks stay.
    Anything else is cut as it prints, with the room the marks would take.
    """
    value = _plain_label(value)
    if isinstance(value, str):
        return repr(_cut(value))
    return _cut(repr(value), _LONGEST_QUOTE + 2)


def _show(value) -> str:
    """A value and its type, the way a refusal shows an example.

    The value is cut as _quoted cuts one, so an answer text passed by
    mistake does not put the whole answer into the message. A numpy
    string, bytes, bool or integer is shown as the plain Python value it
    holds, with that value's type. So a string held in a 0-d array reads
    'a' (str), as a plain string does, where it read np.str_('a') (str_).
    A numpy float keeps its own type name, such as float32, since the type
    a number was stored in decides how it is read.
    """
    if not isinstance(value, np.floating):
        value = _plain_label(value)
    if isinstance(value, str):
        shown = repr(_cut(value))
    else:
        shown = _cut(str(value), _LONGEST_QUOTE + 2)
    return f"{shown} ({type(value).__name__})"


def _closed(shown: str) -> str:
    """A quoted value at the end of a sentence, with one closing mark.

    A value that is not a string is cut as it prints, so it can end in the
    three dots of the cut. Those dots end the sentence, and no full stop is
    added to make four.
    """
    return shown if shown.endswith(".") else shown + "."


# --------------------------------------------------------------------------
# The coincidence matrix, held as per-unit value counts
#
# Alpha only ever reads a unit through its value counts, so that is what gets
# stored. The coincidence matrix of a resample is the sum of the per-unit
# ones, so the bootstrap is a matrix product against a multiplicity matrix
# and never a loop over resamples.
#
# The counts are held as one entry, a cell, for each value a unit uses. There
# are no more cells than ratings. A full table of units by values would be
# nearly all zeros when the grades are decimals, and would grow with the
# square of the number of items.
# --------------------------------------------------------------------------

class _Units:
    """Value counts for the items graded more than once."""

    def __init__(self, item_ids, unit, code, values, level):
        """``unit`` and ``code`` say which item and which value each rating
        is, one entry per rating."""
        self.item_ids = item_ids           # (U,)
        self.values = values               # (V,) the value domain, ascending
        self.level = level

        # One cell per value a unit uses, ordered by unit and then by value.
        width = max(len(values), 1)
        cells, count = np.unique(
            unit.astype(np.int64) * width + code, return_counts=True
        )
        self.cell_unit = cells // width    # (K,)
        self.cell_code = cells % width     # (K,)
        self.cell_count = count.astype(float)
        self.first_cell = np.flatnonzero(
            np.diff(self.cell_unit, prepend=-1)
        )                                  # (U,) where each unit's cells start
        self.sizes = np.bincount(
            unit, minlength=len(item_ids)
        ).astype(float)                    # (U,) ratings per item

        # Interval alpha is a ratio of squared distances, so it does not
        # depend on the unit. The values are scaled by a power of two that
        # puts their range between 1 and 2, which is exact, so the squares
        # neither overflow above about 1e154 nor underflow below about
        # 1e-160. Alpha comes out bit for bit as it would unscaled, wherever
        # unscaled works. The item table scales back to the caller's unit.
        self.exponent = 0
        if level == "interval" and values.size >= 2:
            # Halved before subtracting, so the range itself cannot overflow.
            span = values[-1] / 2 - values[0] / 2
            if span > 0:
                self.exponent = int(np.frexp(span)[1])
                self.values = np.ldexp(values, -self.exponent)

    @classmethod
    def build(cls, data: pd.DataFrame, level: str) -> "_Units":
        per_item = data.groupby("item_id", sort=False)["rating"].transform("size")
        pairable = data[per_item >= 2]
        values, codes = _coded_values(pairable, level)
        item_codes, item_ids = pd.factorize(pairable["item_id"], sort=False)
        return cls(np.asarray(item_ids), item_codes, codes, values, level)

    @cached_property
    def counts(self) -> np.ndarray:
        """The full (U, V) table of ratings per value.

        It is for nominal labels and scales with few values. With many
        distinct values it is large.
        """
        table = np.zeros((self.n_units, len(self.values)))
        table[self.cell_unit, self.cell_code] = self.cell_count
        return table

    @cached_property
    def _by_value(self):
        """The same table as a sparse (V, U) matrix."""
        return _sparse.csr_matrix(
            (self.cell_count, (self.cell_code, self.cell_unit)),
            shape=(len(self.values), self.n_units),
        )

    def resampled_marginals(self, picks: np.ndarray) -> np.ndarray:
        """Ratings per value in each resample, (B, V), from the (B, U)
        multiplicities.

        With few values the full table is small and its product runs several
        times faster than the sparse one. Every count is a whole number, so
        the two give the same figures. Both come back in column order, since
        the order in memory decides how a later sum over values rounds.
        """
        n_values = len(self.values)
        if n_values <= _FEW_VALUES and self.n_units * n_values <= _BLOCK_BUDGET:
            return np.asfortranarray(picks @ self.counts)
        return (self._by_value @ picks.T).T

    @property
    def n_units(self) -> int:
        return len(self.item_ids)

    @property
    def n_distinct(self) -> int:
        """How many distinct values the pairable ratings take. An exact count."""
        return int(np.count_nonzero(self.marginals))

    @cached_property
    def marginals(self) -> np.ndarray:
        """How many of the pairable ratings take each value, (V,)."""
        return np.bincount(
            self.cell_code, weights=self.cell_count, minlength=len(self.values)
        )

    @property
    def identical_items(self) -> bool:
        """True when two or more units all carry the same value counts.

        Alpha reads a unit only through its value counts, and a unit's
        counts and its contribution to the coincidence matrix determine each
        other. So identical counts mean identical contributions. Every item
        bootstrap resample is then the same multiset of units, every resample
        has the same alpha, and the percentile interval is one point. Who
        gave which rating does not enter, so items rated (1, 2) and (2, 1)
        count as the same. The test is exact, on integer counts.
        """
        return self.n_units >= 2 and self.n_patterns == 1

    @cached_property
    def _patterns(self):
        """The distinct sets of value counts among the units.

        Returns the first unit that has each set, and which set each unit
        has. Units are compared with others that use as many values, so the
        loop is over those sizes and not over units.
        """
        ends = np.append(self.first_cell[1:], self.cell_unit.size)
        n_cells = ends - self.first_cell
        which = np.empty(self.n_units, dtype=np.intp)
        chosen = []
        for size in np.unique(n_cells):
            alike = np.flatnonzero(n_cells == size)
            cells = self.first_cell[alike][:, None] + np.arange(size)
            rows = np.hstack([self.cell_code[cells], self.cell_count[cells]])
            _, first, inverse = np.unique(
                rows, axis=0, return_index=True, return_inverse=True
            )
            # some numpy 2.0 releases return the inverse as a column
            which[alike] = len(chosen) + inverse.reshape(-1)
            chosen.extend(alike[first])
        return np.array(chosen, dtype=np.intp), which

    @property
    def n_patterns(self) -> int:
        return len(self._patterns[0])

    def by_pattern(self):
        """One unit for each distinct set of value counts, and a sparse
        (P, U) matrix that says which units have it.

        Units with the same counts disagree by the same amount, so work that
        depends on the resample is done once for each set. Twenty thousand
        items graded by three raters on a 1 to 5 scale have 35 sets at most.
        """
        chosen, which = self._patterns
        place = np.full(self.n_units, -1)
        place[chosen] = np.arange(len(chosen))
        kept = place[self.cell_unit] >= 0
        count = self.cell_count[kept].astype(np.intp)
        distinct = _Units(
            self.item_ids[chosen],
            np.repeat(place[self.cell_unit[kept]], count),
            np.repeat(self.cell_code[kept], count),
            self.values, self.level,
        )
        members = _sparse.csr_matrix(
            (np.ones(self.n_units), (which, np.arange(self.n_units))),
            shape=(len(chosen), self.n_units),
        )
        return distinct, members

    # -- the two halves of alpha ------------------------------------------

    def squared_counts(self) -> np.ndarray:
        """Per unit, the sum of its squared value counts."""
        return np.add.reduceat(self.cell_count ** 2, self.first_cell)

    def numerators(self) -> np.ndarray:
        """Per-unit observed disagreement, the coincidence contribution.

        ``sum over ordered pairs of squared distance, divided by (m - 1)``.
        Every level has a closed form that needs no distance matrix. For
        ordinal this is on the marginals of the data itself.
        """
        if self.level == "nominal":
            return (self.sizes ** 2 - self.squared_counts()) / (self.sizes - 1)
        points = (
            _midranks(self.marginals) if self.level == "ordinal"
            else self.values
        )
        return self.spread_within(points[self.cell_code]) / (self.sizes - 1)

    def spread_within(self, points: np.ndarray) -> np.ndarray:
        """Sum over a unit's ordered pairs of squared differences.

        ``points`` gives each cell a position, (K,), or (B, K) for a block
        of resamples whose positions differ, and the result is (U,) or
        (B, U). Equal to ``2 m sum_c n_c (x_c - mean)^2``, which is how it
        is computed, with each unit's positions first shifted by one of its
        own. The textbook ``m sum n x^2 - (sum n x)^2`` subtracts two nearly
        equal sums. At 0.1 entered twice it leaves rounding noise where the
        answer is zero, and at 1e12 plus a spread of 1e-3 it loses every
        digit. A unit with one distinct value gets exactly zero.
        """
        unit, first = self.cell_unit, self.first_cell
        away = points - points[..., first][..., unit]
        mean = np.add.reduceat(away * self.cell_count, first, axis=-1)
        mean /= self.sizes
        away -= mean[..., unit]
        away *= away
        away *= self.cell_count
        spread = np.add.reduceat(away, first, axis=-1)
        spread *= 2 * self.sizes
        return spread

    def expected(self, marginals) -> float:
        """The chance-disagreement denominator, before dividing by n(n-1)."""
        return float(
            _expected_batch(
                self, marginals[None, :], marginals.sum(keepdims=True)
            )[0]
        )

    @property
    def is_degenerate(self) -> bool:
        """True when every pairable rating is the same value.

        Alpha has no denominator then. This comes from a scale nobody varied.
        It is not perfect agreement, and the two call for different responses.
        Decided by counting distinct values, so rounding in the expected
        disagreement cannot turn a constant scale into a defined alpha.
        """
        return self.n_units > 0 and self.n_distinct < 2

    def alpha(self) -> float:
        """Alpha, or NaN when the data cannot carry one.

        Two items is the floor. One item gives arithmetic that looks like a
        reliability estimate and is not one, and a reader skimming a report
        will quote whatever number is in front of them. Fewer than two
        distinct pairable values is the other case, decided by count.
        """
        if self.n_units < 2 or self.n_distinct < 2:
            return float("nan")
        n = self.marginals.sum()
        expected = self.expected(self.marginals)
        observed = self.numerators().sum()
        return float(_zero_alpha(1.0 - (n - 1) * observed / expected))

    # -- the item table ----------------------------------------------------

    def item_table(self) -> pd.DataFrame:
        """Each item's disagreement, averaged over its ordered pairs.

        Dividing the coincidence contribution by the grading count turns it
        into the mean squared distance between two randomly picked ratings
        of that item. An item graded ten times and one graded twice with the
        same spread land on the same number.
        """
        columns = ["item_id", "n_ratings", "disagreement", "vs_chance"]
        if self.n_units == 0:
            return pd.DataFrame(columns=columns)

        n = self.marginals.sum()
        expected = self.expected(self.marginals)

        disagreement = self._exact_disagreement()
        if disagreement is None:
            disagreement = self.numerators() / self.sizes
        chance = (
            expected / (n * (n - 1)) if self.n_distinct >= 2 else float("nan")
        )

        table = pd.DataFrame({
            "item_id": self.item_ids,
            "n_ratings": self.sizes.astype(int),
            "disagreement": disagreement,
            "vs_chance": disagreement / chance,
        })
        table = (
            table.sort_values("disagreement", ascending=False, kind="mergesort")
            .reset_index(drop=True)
        )
        if self.exponent:
            # Back to the caller's unit after sorting, so the order holds
            # where a squared distance is too large or too small for a float.
            with np.errstate(over="ignore", under="ignore"):
                table["disagreement"] = np.ldexp(
                    table["disagreement"].to_numpy(), 2 * self.exponent
                )
        return table

    def _exact_disagreement(self):
        """Each item's disagreement with a single rounding, or None.

        The table is sorted, so two items that disagree by the same amount
        must come out as the same float, or rounding noise decides which is
        listed first. Nominal counts are whole numbers. Midranks are
        multiples of a half, and whole or half grades stay multiples of one
        power of two after scaling. Each position is then a whole number
        times that power, and so is every sum below. A float holds such a
        sum exactly while it stays under 2**53, and only the last division
        rounds. Grades such as 0.1 sit on no such grid, and None sends the
        caller back to ``numerators``.
        """
        pairs = self.sizes * (self.sizes - 1)
        if self.level == "nominal":
            return (self.sizes ** 2 - self.squared_counts()) / pairs
        points = (
            _midranks(self.marginals) if self.level == "ordinal"
            else self.values
        )[self.cell_code]
        used = points[points != 0]
        if used.size == 0 or not np.isfinite(used).all():
            return None
        # The finest power of two among the points. Each point is a 53-bit
        # whole number times a power of two, and its lowest set bit says how
        # fine that power has to be.
        fraction, exponent = np.frexp(np.abs(used))
        digits = np.ldexp(fraction, 53).astype(np.int64)
        lowest = np.frexp((digits & -digits).astype(float))[1] - 1
        shift = int(53 - (exponent + lowest).min())
        with np.errstate(over="ignore"):
            whole = np.ldexp(points, shift)
        if not np.abs(whole).max() < 2.0 ** 52:
            return None
        away = whole - whole[self.first_cell][self.cell_unit]
        weighted = away * self.cell_count
        total = np.add.reduceat(weighted, self.first_cell)
        squares = np.add.reduceat(weighted * away, self.first_cell)
        product = self.sizes * squares
        if not product.max() < 2.0 ** 53:
            return None
        # Sum over ordered pairs is 2 (m sum x^2 - (sum x)^2), in units of
        # the grid squared.
        return np.ldexp((product - total * total) / pairs, 1 - 2 * shift)


def _interval_spread(counts: np.ndarray, sizes: np.ndarray,
                     values: np.ndarray) -> np.ndarray:
    """Sum over ordered pairs of squared differences, for each row of counts.

    Equal to ``2 m sum_c n_c (v_c - mean)^2``, which is how it is computed.
    Each row's values are first shifted by the smallest value that row uses,
    so two ratings a hair apart are subtracted exactly and not lost against
    their size. A row with fewer than two distinct values gets exactly zero.
    ``counts`` is (rows, V) and ``sizes`` is each row's total.
    """
    present = counts > 0
    anchor = values[np.argmax(present, axis=1)]
    shifted = values[None, :] - anchor[:, None]
    mean = (counts * shifted).sum(axis=1) / sizes
    deviation = shifted - mean[:, None]
    spread = 2 * sizes * (counts * deviation ** 2).sum(axis=1)
    return np.where(present.sum(axis=1) >= 2, spread, 0.0)


def _midranks(marginals: np.ndarray) -> np.ndarray:
    """Where each value sits among all the ratings, for one set of marginals
    or a row of them for each resample.

    Krippendorff's ordinal metric is

        d(c, k) = (sum of marginals from c to k, minus half of each end)^2

    The run from c to k less half of each end is the count of ratings up to
    the middle of k, less the count up to the middle of c. So the distance is
    the squared difference of two midranks, and ordinal alpha is interval
    alpha on the midranks. They depend on how the ratings were distributed,
    so each resample has its own. Every midrank is a multiple of a half, so
    differences of them are exact.
    """
    return np.cumsum(marginals, axis=-1) - marginals / 2


# --------------------------------------------------------------------------
# The bootstrap
# --------------------------------------------------------------------------

def _bootstrap(units, confidence, wanted, n_boot, seed):
    """Percentile interval over resampled items.

    Returns the bounds, how many resamples were asked for, and how many came
    back defined. A resample is undefined when every rating in it is the
    same value, which is the unanimous case, so dropping those biases the
    upper bound downward. Past a fixed share of them the interval is refused
    rather than reported. Undefined is decided by counting distinct values
    in the resample, never by a float compared with zero.

    Nothing is drawn when every resample would be the same data, since a
    bootstrap needs at least two units that differ before its spread says
    anything about sampling error. That is one unit, or units that all
    carry the same value counts (``_Units.identical_items``). The bounds
    are then NaN, with the
    requested count and no usable resamples, as kappa reports the same case.
    """
    if not wanted:
        return float("nan"), float("nan"), 0, 0
    n_boot = _check_n_boot(n_boot)

    if units.n_units < 2 or units.identical_items:
        # One item, or items that are all alike, resample to the same data
        # every time. Any width drawn around it would be a property of the
        # arithmetic, not the data.
        return float("nan"), float("nan"), n_boot, 0

    alphas = _resample_alphas(units, n_boot, seed)
    good = alphas[np.isfinite(alphas)]
    usable = int(good.size)

    if usable < _MIN_USABLE_SHARE * n_boot:
        return float("nan"), float("nan"), n_boot, usable

    tail = (1 - confidence) / 2
    lo = float(np.percentile(good, 100 * tail))
    hi = float(np.percentile(good, 100 * (1 - tail)))
    return lo, hi, n_boot, usable


def _resample_alphas(units, n_boot, seed) -> np.ndarray:
    """Alpha for every resample, computed in blocks and never one at a time.

    Each resample is a multiplicity vector over items. The coincidence
    matrix is additive over items, so a block of resamples is one matrix
    product against the per-item quantities. Memory goes with the ratings
    and the size of a block, and never with items times distinct values.
    """
    rng = np.random.default_rng(seed)
    n_units, n_values = units.n_units, len(units.values)
    ordinal = units.level == "ordinal"

    if ordinal:
        patterns, members = units.by_pattern()
        n_cells = patterns.cell_unit.size
    else:
        fixed_numerators = units.numerators()
        n_cells = 0
    block = _block_size(n_boot, n_units, n_values, n_cells)

    out = np.empty(n_boot)
    for start in range(0, n_boot, block):
        size = min(block, n_boot - start)
        idx = rng.integers(0, n_units, size=(size, n_units))
        picks = _multiplicities(idx, n_units)

        marginals = units.resampled_marginals(picks)    # (size, V)
        totals = marginals.sum(axis=1)                  # (size,)

        if ordinal:
            # An item's disagreement depends on the midranks of the resample
            # it was drawn into, so it is worked out in every one.
            spread = patterns.spread_within(
                _midranks(marginals)[:, patterns.cell_code]
            )
            spread /= patterns.sizes - 1
            drawn = (members @ picks.T).T
            observed = (drawn * spread).sum(axis=1)
        else:
            observed = picks @ fixed_numerators
        expected = _expected_batch(units, marginals, totals)

        # an exact count, so rounding in expected cannot define a resample
        # whose ratings are all one value
        defined = (marginals > 0).sum(axis=1) >= 2
        safe = np.where(defined, expected, 1.0)
        alphas = _zero_alpha(1.0 - (totals - 1) * observed / safe)
        out[start:start + size] = np.where(defined, alphas, np.nan)

    return out


def _zero_alpha(alphas):
    """Alpha, with any value within rounding of zero set to zero.

    Alpha is one minus a ratio. A ratio that is one in exact arithmetic
    can come out an ulp or so off, and alpha then reads -2.2e-16, which a
    summary prints as a long negative number. A value within
    _RESAMPLED_ULPS units in the last place of 1 of zero is zero. NaN
    stays NaN. Takes one number or an array and returns the same.
    """
    tolerance = _RESAMPLED_ULPS * np.spacing(1.0)
    return np.where(np.abs(alphas) <= tolerance, 0.0, alphas)


def _block_size(n_boot: int, n_units: int, n_values: int,
                n_cells: int = 0) -> int:
    """Resamples per block, so one block's arrays stay inside the budget.

    A resample costs about four floats per item, for the index row, its
    offset, the bincount and the multiplicity row. It costs about four per
    value, for the marginals and the arrays made from them. At the ordinal
    level it also costs about four per cell, one for each value that each
    distinct item uses, since every resample has its own midranks. A block is never
    smaller than one resample, so a single resample larger than the budget
    still runs.
    """
    per_resample = max(4 * (n_units + n_values + n_cells), 1)
    return int(max(1, min(n_boot, _BLOCK_BUDGET // per_resample)))


def _multiplicities(idx: np.ndarray, n_units: int) -> np.ndarray:
    """How many times each item was drawn, per resample.

    One bincount over the flattened index matrix. Building this with
    np.add.at, or worse a loop, is where a vectorised bootstrap quietly
    stops being one. ``idx`` is used up. Each row is shifted in place, since
    a shifted copy would be as large as the draw itself.
    """
    n_boot = idx.shape[0]
    idx += np.arange(n_boot)[:, None] * n_units
    flat = np.bincount(idx.ravel(), minlength=n_boot * n_units)
    return flat.reshape(n_boot, n_units).astype(float)


def _expected_batch(units, marginals, totals) -> np.ndarray:
    """Expected disagreement for each row of marginals, at any level.

    Exactly zero for a row with fewer than two distinct values. Still,
    decide definedness from ``(marginals > 0).sum(axis=1)``, the exact count,
    rather than from this float.

    The midranks of n ratings always average n / 2, weighted by how often
    each is used, so the ordinal sum over ordered pairs is
    ``2 n sum_c n_c (g_c - n / 2)^2``.
    """
    if units.level == "nominal":
        return totals ** 2 - (marginals ** 2).sum(axis=1)
    if units.level == "ordinal":
        away = _midranks(marginals)
        away -= totals[:, None] / 2
        away *= away
        away *= marginals
        return 2 * totals * away.sum(axis=1)
    return _interval_spread(marginals, totals, units.values)


# --------------------------------------------------------------------------
# Leave one rater out
# --------------------------------------------------------------------------

def _dropout_table(data: pd.DataFrame, level: str, alpha: float) -> pd.DataFrame:
    """Alpha recomputed without each rater, and why it is missing when it is.

    A NaN here has four possible causes and they call for different
    responses, so each gets its own note. Losing the overlap means the
    design depended on that rater. Losing the variance means the graders who
    remain agreed on everything, which is a finding rather than a fault.
    """
    columns = ["rater_id", "n_ratings", "alpha_without", "delta", "note"]
    raters = list(dict.fromkeys(data["rater_id"]))
    if len(raters) < 2:
        return pd.DataFrame(columns=columns)

    rows = []
    for rater in raters:
        kept = data[data["rater_id"] != rater]
        n_ratings = int((data["rater_id"] == rater).sum())

        if kept["rater_id"].nunique() < 2:
            note, without = _NOTE_SINGLE_RATER, float("nan")
        else:
            units = _Units.build(kept, level)
            without = units.alpha()
            if units.n_units == 0:
                note = _NOTE_NO_OVERLAP
            elif units.is_degenerate:
                # checked before the item count, because "they agreed on
                # everything" is the more specific finding and the one worth
                # acting on. The count is why there is no number; the
                # agreement is what happened.
                note = _NOTE_NO_VARIANCE
            elif units.n_units < 2:
                note = _NOTE_ONE_ITEM
            else:
                note = ""

        rows.append({
            "rater_id": rater,
            "n_ratings": n_ratings,
            "alpha_without": without,
            "delta": without - alpha,
            "note": note,
        })

    table = pd.DataFrame(rows, columns=columns)
    return (
        table.sort_values(
            "delta", ascending=False, na_position="last", kind="mergesort"
        )
        .reset_index(drop=True)
    )


# --------------------------------------------------------------------------
# The two kappas, for people who expect them
# --------------------------------------------------------------------------

def cohens_kappa(
    r1: Sequence,
    r2: Sequence,
    confidence: float = 0.95,
    n_boot: int = 1000,
    seed: Optional[int] = None,
) -> KappaResult:
    """Cohen's kappa between two raters who both graded every item.

    Parameters
    ----------
    r1, r2
        Aligned ratings, one entry per item. Each is a list, tuple, 1-D
        array, Series or other ordered iterable, read once. A DataFrame, a
        dict, a set, a single value such as a string, bytes, a bytearray or
        a memoryview, and an array with more than one dimension are refused,
        since each would be read as something other than one rating per
        item. An item where either rating is missing (None, NaN of any float
        width, pd.NA, or a masked entry of a numpy masked array) is dropped,
        and ``n_dropped`` says how many were. A missing rating is never a
        category, so two missing ratings never count as agreement. Labels
        are compared as given, the way ``rater_agreement`` compares them at
        the nominal level. "1" and "01" are two labels, 1 and 1.0 are one, a
        tuple is one label, a rating held in a 0-d array is the value it
        holds, an empty string is refused, and a mix of strings with other
        values, or of booleans with numbers, is refused.

        Ratings pair by position. The first rating of r1 goes with the first
        rating of r2, and so on. A pandas index is never used to align them.
        It is only checked. Two pandas Series whose indexes hold a shared
        label at different positions are refused, since pairing them by
        position would match different items. That covers the same labels in
        a different order, and indexes that share some labels, such as one
        with an item dropped. Sort both the same way first, or reindex one on
        the other, such as ``r2.reindex(r1.index)``. Labels are compared by
        value, and two missing labels count as the same label. Series whose
        indexes match, or share no label, pair by position as lists do.
    confidence
        Nominal coverage of the interval, default 0.95.
    n_boot
        Bootstrap resamples of items, a whole number of at least 1. The run
        time grows with it, and the notes give the cost.
    seed
        Seeds the bootstrap. Set it in anything you publish. It takes
        None, a non-negative whole number, or a numpy SeedSequence or
        Generator. Anything else is refused, whether or not a bootstrap
        runs.

    Returns
    -------
    KappaResult

    Notes
    -----
    The interval is a percentile bootstrap over items. A resample where
    every rating falls in one category has no kappa, because chance
    agreement is already total. Those resamples are left out, and when
    more than 10% of them are, there is no interval, the same rule
    ``rater_agreement`` applies to alpha. Fewer than two distinct rating
    patterns gives no interval either, where an item's pattern is the pair
    of ratings it got, since every resample would be the same data. Ten
    items all rated "a" by one rater and "b" by the other are one pattern.

    On large data the interval is nearly all of the run time. Kappa itself
    reads the items once. The bootstrap draws ``n_boot`` resamples of all of
    them, so its time grows with the number of items times ``n_boot``. At
    the default of 1,000 resamples, 100,000 items took about 2 seconds on
    one machine, where kappa itself took under 0.1. ``n_boot=100`` took
    about 0.2 seconds, and its bounds moved about three times as much from
    seed to seed. The interval cannot be switched off. At 95%, fewer than 40
    resamples leave less than one in each tail, and the summary says so. The
    resamples are drawn in blocks, so memory stays about the same however
    large ``n_boot`` is.

    The interval runs narrow on small samples. In
    ``examples/small_n_agreement_coverage_study.py``, two categories and a
    population kappa of 0.61, the 95% interval held the population kappa
    in 94% of samples at 60 to 120 items, 92.5% at 40, 90.5% at 30 and 81%
    at 20, counting a sample with no interval as a miss. At 20 items 9% of
    samples had no interval, and the population kappa sat under the lower
    bound in 5.5% of them, where 2.5% is the target. At 10 items nearly
    half had no interval. So a lower bound from fewer than about 40 items
    reads as more reassuring than the data support.

    One item gets a kappa, where rater_agreement withholds alpha below two
    items. Kappa is defined whenever two categories appear, and this
    function returns it as 0.6.0 did, with no interval and a summary that
    says so. One item is still no reliability estimate, so do not read a
    one-item kappa as one.

    Kappa moves with how often each category gets used, so two raters score
    lower on a lopsided scale than on a balanced one at the same accuracy.
    Krippendorff's alpha has the same dependence, because it corrects for
    chance the same way. Two raters who agree on 90 of 100 items score
    kappa 0.800 and alpha 0.801 when both categories are used equally often,
    and kappa 0.444 and alpha 0.447 when one category takes 90% of the
    ratings. What alpha adds is missing ratings, more than two raters and
    ordered scales. This is here for compatibility.
    """
    # Object arrays keep each label as given. A plain asarray turns a list
    # holding "a" and 1 into the strings "a" and "1".
    a = _as_labels(r1, "r1")
    b = _as_labels(r2, "r2")
    if a.size == 0:
        raise ValueError("r1 and r2 must not be empty")
    if a.shape != b.shape:
        raise ValueError(
            f"r1 and r2 must be the same length, got {a.size} and {b.size}"
        )
    # Ratings pair by position, so two Series holding the same items in
    # different orders are refused, as compare_paired refuses them.
    _check_same_order(r1, r2, "r1", "r2")
    confidence = _check_confidence(confidence)
    n_boot = _check_n_boot(n_boot)
    _check_seed(seed)

    missing = np.asarray(pd.isna(a), dtype=bool) | np.asarray(pd.isna(b), dtype=bool)
    n_dropped = int(missing.sum())
    a, b = a[~missing], b[~missing]
    if a.size == 0:
        raise InsufficientDataError(
            f"r1 and r2 must share at least one item rated by both, got none "
            f"of {n_dropped} once items with a missing rating were dropped. "
            f"Kappa needs items with a rating from each rater."
        )

    n = a.size
    _, codes = _codes(np.concatenate([a, b]), "nominal", "r1 and r2")
    first, second = codes[:n], codes[n:]
    n_categories = int(codes.max()) + 1

    observed = np.count_nonzero(first == second) / n
    expected = float(
        np.bincount(first, minlength=n_categories).astype(float)
        @ np.bincount(second, minlength=n_categories)
    ) / (n * n)
    # one category in all means chance agreement is total, so no kappa
    kappa = (
        float("nan") if n_categories < 2
        else (observed - expected) / (1 - expected)
    )

    # Kappa reads an item only through its pair of labels, so a resample is
    # counted by pair and never by item. Every count is a whole number, so
    # the figures are the ones a count by item gives.
    pairs, pair_of_item = np.unique(
        first * n_categories + second, return_inverse=True
    )
    sides = pairs // n_categories, pairs % n_categories
    alike = (sides[0] == sides[1]).astype(float)
    by_label = [_by_label(side, n_categories) for side in sides]

    def per_block(idx):
        drawn = _multiplicities(pair_of_item[idx], pairs.size)
        return _cohen_draws(drawn, alike, *by_label, n)

    ci_low, ci_high, usable, resampled = _kappa_interval(
        per_block, n, pairs.size, 2 * n_categories, confidence, n_boot, seed,
    )

    return KappaResult(
        kappa=float(kappa),
        p_observed=float(observed),
        p_expected=float(expected),
        n_items=int(n),
        n_raters=2,
        n_categories=n_categories,
        method="cohen",
        ci_low=ci_low,
        ci_high=ci_high,
        confidence=confidence,
        n_boot=n_boot,
        n_boot_usable=usable,
        resampled=resampled,
        n_dropped=n_dropped,
        n_ratings_per_item=2,
    )


def fleiss_kappa(
    ratings: pd.DataFrame,
    confidence: float = 0.95,
    n_boot: int = 1000,
    seed: Optional[int] = None,
) -> KappaResult:
    """Fleiss' kappa on long-format ratings with a fixed rater count.

    Parameters
    ----------
    ratings
        Same shape as ``rater_agreement`` takes, checked the same way. Every
        item must have the same number of ratings, which is what Fleiss is
        defined on. Rows with a missing rating are dropped first, so an item
        that loses one is short and the frame is refused as ragged. Labels
        are compared as given, the way ``rater_agreement`` compares them at
        the nominal level.
    confidence
        Nominal coverage of the interval, default 0.95.
    n_boot
        Bootstrap resamples of items, a whole number of at least 1. The run
        time grows with it, and the notes give the cost.
    seed
        Seeds the bootstrap. Set it in anything you publish. It takes
        None, a non-negative whole number, or a numpy SeedSequence or
        Generator. Anything else is refused, whether or not a bootstrap
        runs.

    Returns
    -------
    KappaResult
        ``n_ratings_per_item`` is the fixed count the statistic uses.
        ``n_raters`` is how many distinct raters appear, which can be more
        when different raters graded different items.

    Notes
    -----
    The interval is a percentile bootstrap over items, with the same rules
    as ``cohens_kappa`` for resamples that have no kappa. Fewer than two
    distinct rating patterns, where an item's pattern is how many of its
    ratings fell in each category, gives no interval.

    On large data the interval is most of the run time. The bootstrap draws
    ``n_boot`` resamples of all the items, so its time grows with the number
    of items times ``n_boot``. At the default of 1,000 resamples, 100,000
    items with three ratings each took about 2.5 seconds on one machine, where
    everything else took about 0.2. ``n_boot=100`` took about 0.4 seconds,
    and its bounds moved about three times as much from seed to seed. The
    interval cannot be switched off. At 95%, fewer than 40 resamples leave
    less than one in each tail, and the summary says so. The resamples are
    drawn in blocks, so memory stays about the same however large ``n_boot``
    is.

    The interval runs a little narrow on small samples. In
    ``examples/small_n_agreement_coverage_study.py``, three raters on two
    categories with a population kappa of 0.60, the 95% interval held the
    population kappa in 94% to 94.5% of samples at 30 to 100 items, 92% at
    20, 91% at 15 and 83% at 10, counting a sample with no interval as a
    miss. At small sizes the misses fall mostly above the upper bound.

    One item gets a kappa, where rater_agreement withholds alpha below two
    items. Kappa is defined whenever two categories appear, and this
    function returns it as 0.6.0 did, with no interval and a summary that
    says so. One item is still no reliability estimate, so do not read a
    one-item kappa as one.
    """
    confidence = _check_confidence(confidence)
    n_boot = _check_n_boot(n_boot)
    _check_seed(seed)
    data = _clean(ratings)

    per_item = data.groupby("item_id", sort=False)["rating"].size()
    if per_item.nunique() != 1:
        raise ValueError(
            f"Fleiss' kappa needs the same number of ratings on every item, "
            f"got between {per_item.min()} and {per_item.max()}. Ragged "
            f"grading is the normal case and rater_agreement handles it."
        )

    per_item_count = int(per_item.iloc[0])
    if per_item_count < 2:
        raise ValueError("Fleiss' kappa needs at least two ratings per item")

    # Every item has the same two or more ratings, so every item is a unit.
    units = _Units.build(data, "nominal")
    categories = units.values

    m = per_item_count
    n_items = units.n_units
    proportions = units.marginals / (n_items * m)
    agreement = (units.squared_counts() - m) / (m * (m - 1))

    observed = float(agreement.mean())
    expected = float((proportions ** 2).sum())
    # one category in all means chance agreement is total, so no kappa
    kappa = (
        float("nan") if len(categories) < 2
        else (observed - expected) / (1 - expected)
    )

    def per_block(idx):
        picks = _multiplicities(idx, n_items)
        return _fleiss_draws(
            picks, agreement, units.resampled_marginals(picks), m
        )

    ci_low, ci_high, usable, resampled = _kappa_interval(
        per_block, n_items, units.n_patterns, len(categories), confidence,
        n_boot, seed,
    )

    return KappaResult(
        kappa=float(kappa),
        p_observed=observed,
        p_expected=expected,
        n_items=int(n_items),
        n_raters=int(data["rater_id"].nunique()),
        n_categories=int(len(categories)),
        method="fleiss",
        ci_low=ci_low,
        ci_high=ci_high,
        confidence=confidence,
        n_boot=n_boot,
        n_boot_usable=usable,
        resampled=resampled,
        n_dropped=0,
        n_ratings_per_item=m,
    )


def _kappa_interval(per_block, n_items, n_patterns, width, confidence,
                    n_boot, seed):
    """Percentile interval on kappa over resampled items.

    Returns the bounds, how many resamples came back defined, and whether
    any were drawn. ``n_patterns`` counts distinct rating patterns, where a
    pattern is the ratings one item got. It does not count items whose
    ratings differ from each other. Perfect agreement on two categories is
    two patterns, so it is resampled. Below two patterns every resample is
    the same data, so nothing is drawn. ``per_block`` maps a block of
    resamples, one row of drawn items each, to kappas, NaN where a resample
    has every rating in one category. Those are dropped, and past the share
    ``rater_agreement`` allows the interval is refused.
    """
    if n_patterns < 2:
        return float("nan"), float("nan"), 0, False

    rng = np.random.default_rng(seed)
    block = _block_size(n_boot, n_items, width)
    draws = np.empty(n_boot)
    for start in range(0, n_boot, block):
        size = min(block, n_boot - start)
        idx = rng.integers(0, n_items, size=(size, n_items))
        draws[start:start + size] = per_block(idx)

    good = draws[np.isfinite(draws)]
    usable = int(good.size)
    if usable < _MIN_USABLE_SHARE * n_boot:
        return float("nan"), float("nan"), usable, True

    tail = (1 - confidence) / 2
    low = float(np.percentile(good, 100 * tail))
    high = float(np.percentile(good, 100 * (1 - tail)))
    return low, high, usable, True


def _kappa_from(observed, expected, defined) -> np.ndarray:
    """(p_o - p_e) / (1 - p_e) where defined, NaN elsewhere."""
    safe = np.where(defined, 1.0 - expected, 1.0)
    return np.where(defined, (observed - expected) / safe, np.nan)


def _by_label(codes: np.ndarray, n_categories: int):
    """Which pairs of labels hold each label on one side, as a sparse
    (label, pair) matrix. It holds one entry a pair, however many labels
    there are."""
    n = codes.size
    return _sparse.csr_matrix(
        (np.ones(n), (codes, np.arange(n))), shape=(n_categories, n)
    )


def _cohen_draws(drawn, alike, first_by_label, second_by_label,
                 n) -> np.ndarray:
    """Cohen's kappa for each resample of n items.

    ``drawn`` counts how often each pair of labels came up, one row a
    resample, and ``alike`` is 1 for a pair whose two labels match.
    """
    first = (first_by_label @ drawn.T).T
    second = (second_by_label @ drawn.T).T
    observed = (drawn @ alike) / n
    expected = (first * second).sum(axis=1) / (n * n)
    defined = ((first + second) > 0).sum(axis=1) >= 2
    return _kappa_from(observed, expected, defined)


def _fleiss_draws(picks, agreement, used, m) -> np.ndarray:
    """Fleiss' kappa for each row of item multiplicities. ``used`` is how
    many ratings each category got in that resample."""
    n = agreement.size
    observed = (picks @ agreement) / n
    expected = ((used / (n * m)) ** 2).sum(axis=1)
    defined = (used > 0).sum(axis=1) >= 2
    return _kappa_from(observed, expected, defined)
