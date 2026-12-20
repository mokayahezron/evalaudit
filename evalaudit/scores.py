"""Confidence intervals on a single eval score.

The most common missing piece in published eval results is the interval
around a pass rate. At n=50 the interval is about +/- 10 points at an 85%
pass rate and +/- 13 points at 50%. That is the uncertainty in one score. A
difference between two systems has its own interval, from
:mod:`evalaudit.compare`, and on paired data it is often much narrower than
either score's.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import ItemsView, Iterator, KeysView, MappingView
from decimal import Decimal
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats as _stats

from ._types import (
    InsufficientDataError,
    ScoreCI,
    _check_confidence,
    _check_n_boot,
    _check_seed,
)
from ._types import (
    _NARROW_TYPES,
    _a_kind,
    _held_label,
    _is_narrow,
    _is_narrow_scalar,
    _same_score_values,
    _through_buffer,
    _width,
)

__all__ = ["score_ci"]

_VALID_METHODS = {"auto", "wilson", "bootstrap", "t"}


def score_ci(
    scores: Sequence[float],
    method: str = "auto",
    confidence: float = 0.95,
    n_boot: int = 10000,
    seed: Optional[int] = None,
) -> ScoreCI:
    """Confidence interval on an eval score.

    Parameters
    ----------
    scores
        Binary (0/1) or continuous values, one per evaluated item. A list,
        tuple, 1-D numpy array or pandas Series. Booleans count as 0 and 1.
        Anything that is not one-dimensional is refused, so a 2-D array or a
        DataFrame has to be reduced to one score per item first. Strings
        are refused, numeric strings such as '1' included, since a label
        column read as numbers gives a pass rate nobody measured. Missing
        values (None, NaN, pd.NA, or a masked entry of a numpy masked
        array) and infinities are refused with their position. Nothing is
        dropped, so drop or fill those items before the call.
    method
        ``"auto"`` picks Wilson for binary data and bootstrap for continuous.
        ``"wilson"`` is the score interval for a proportion. Use it rather than
        the normal approximation, which is visibly wrong at small n and near
        the boundaries, and can return bounds outside [0, 1]. It refuses
        scores that are not 0 or 1. Wilson counts passes, and on other scores
        the count it built the interval from did not match the mean printed
        beside it. The bootstrap is the interval for a mean.
        ``"bootstrap"`` is the percentile bootstrap of the mean. It needs at
        least 2 scores that are not all the same. On one score, or on scores
        that are all equal, every resample has the same mean, so it raises
        :class:`InsufficientDataError` instead of an interval of width zero.
        On few scores it runs too narrow, and summary() says so below 20.
        In a seeded study of 4,000 samples per size, the 95% interval held
        the true mean of normal scores on 49.2% of samples at 2 scores,
        75.5% at 3, 80.5% at 4, 83.3% at 5, 85.4% at 6, 89.4% at 10, 92.1%
        at 20 and 93.5% at 50. On exponential scores, which are skewed, it
        held the mean on 46.2%, 70.3%, 74.7%, 78.6%, 81.5%, 85.9%, 89.8%
        and 93.0% at the same sizes.
        ``examples/small_sample_bootstrap_study.py`` reproduces these
        figures. A mean that is zero up to floating-point rounding, in the
        scores or in a resample, counts as zero.
        A float32 or float16 score is read as stored. float32 holds 0.1 as
        0.10000000149, so tenths that cancel can leave a mean near 1e-9.
        Storing a number in such a type moves it by at most half a unit in
        the last place of that type, and a whole number is taken to be
        exact. So a mean, of the scores or of a resample, also counts as
        zero when its size is at most the mean of those amounts over the
        scores in it, worked out with the same draw. That covers the
        estimate, with every method. Tenths, thirds and whole points put
        zero in the same places while that mean amount is under half the
        smallest step a mean can take, which is 0.1 / n for tenths on n
        scores. A float32 tenth below 1 carries at most 3e-8, so that
        holds past a million scores. A float16 tenth below 1 carries up to
        2.4e-4, so float16 tenths depart from whole points from a few
        hundred scores on. The rule cannot tell which values the type
        holds exactly, and it zeroes any mean within the amount. So a mean
        of float32 scores near 1e6 that differ by halves can read as zero,
        and so can a mean of float16 halves near 512 or of float16
        multiples of 2^-20. Pass such scores in float64. Two different
        stored values of one type are two scores, and equal ones are one.
        A float32 score and a wider number are one score when the wider
        number stored as float32 gives that score.
        ``"t"`` is the Student-t interval on the mean. It is for continuous
        scores and refuses 0/1 data, where it can run past [0, 1] and has
        width zero when every score is the same. Wilson is the interval for
        that data. It also refuses a single score, since one score has no
        variance to estimate, and continuous scores that are all the same,
        where its width would be zero. ``_refuse_t`` says which refusal an
        input gets.
    confidence
        Nominal coverage, a number strictly between 0 and 1, default 0.95.
        A numpy float32 or float16 level is read as the shortest decimal
        its own type prints, so np.float32(0.95) is 0.95 and not
        0.949999988079071.
    n_boot
        Bootstrap resamples, a positive whole number. It is checked for
        every method. 1000 is enough for a consulting report; the default is
        generous. On a large eval the resamples are drawn in blocks, so
        memory stays bounded whatever the number of items.
    seed
        Seeds the bootstrap so results are reproducible. Always set this in
        anything you publish. None, a non-negative whole number, or a numpy
        SeedSequence or Generator. Anything else is refused for every
        method, a bool or a list included.

    Returns
    -------
    ScoreCI

    Raises
    ------
    InsufficientDataError
        The scores are valid but too few or too uniform for the method.
        It is a ValueError.
    ValueError
        The arguments are not valid, or the scores are so large that the
        mean or a bound overflows.

    Examples
    --------
    >>> score_ci([1] * 42 + [0] * 8).summary()
    '84.0% pass rate (95% CI: 71.5% to 91.7%, n=50). ...'
    """
    n_boot = _check_n_boot(n_boot)
    _check_seed(seed)
    x, widths = _read_scores(scores, "scores")
    n = len(x)
    if n == 0:
        raise ValueError("scores must not be empty")
    _check_finite(x, "scores")
    if method not in _VALID_METHODS:
        raise ValueError(f"method must be one of {_VALID_METHODS}, got {method!r}")
    confidence = _check_confidence(confidence)

    binary = _is_binary(x)

    if method == "auto":
        method = "wilson" if binary else "bootstrap"

    # What storage in float32 or float16 could have moved each score, and
    # the scores with every pair that is one score made one value.
    bounds = _storage_bounds(x, widths)
    same = _one_value_per_score(x, widths)
    estimate = _zero_up_to_rounding(np.mean(x), x, bounds=_mean_of(bounds))

    if method == "wilson":
        if not binary:
            _refuse_wilson(x)
        k = int(np.sum(x))
        ci_low, ci_high = _wilson(k, n, confidence)
    elif method == "bootstrap":
        _refuse_bootstrap(same, binary, x)
        ci_low, ci_high = _bootstrap_mean(x, confidence, n_boot, seed, bounds)
    else:  # "t"
        _refuse_t(same, binary, x)
        alpha = 1 - confidence
        sem = float(np.std(x, ddof=1) / np.sqrt(n))
        if sem == 0:
            # The scores vary, since _refuse_t passed them, so a zero here
            # is underflow in the squared deviations.
            _refuse_underflow("scores", "the scores")
        t_crit = _stats.t.ppf(1 - alpha / 2, df=n - 1)
        ci_low = estimate - t_crit * sem
        ci_high = estimate + t_crit * sem

    _refuse_overflow("scores", (x,), estimate, ci_low, ci_high)

    return ScoreCI(
        estimate=estimate,
        ci_low=ci_low,
        ci_high=ci_high,
        n=n,
        method=method,
        binary=binary,
        confidence=confidence,
        n_boot=n_boot if method == "bootstrap" else None,
    )


def _as_scores(values, name: str) -> np.ndarray:
    """One score per item, as stored, as a float64 array. See _read_scores."""
    return _read_scores(values, name)[0]


def _read_scores(values, name: str):
    """One score per item as stored, and the type each was stored in.

    Returns the scores as a float64 array and, when any came as float32 or
    float16, the size in bytes of the type each was stored in, 2 for
    float16, 4 for float32 and 8 for anything else. When none did, the
    second is None. A ValueError names ``name``.

    Lists, tuples, 1-D numpy arrays and pandas Series are accepted, and so
    are an array.array and a memoryview, read through the buffer protocol
    so their type is known. The pandas index is ignored, so scores line up
    by position. Booleans become 0 and 1. None and pd.NA become NaN, so the
    finite check that follows refuses them by position, the same as NaN.
    So does a masked entry of a numpy masked array, whatever value sits
    under the mask. np.asarray drops the mask, which used to count the
    masked values as scores. A score held in a 0-d array is read as the
    value it holds, and a masked one as missing, the way the label
    functions read a label.

    Every score is read as stored. A float32 or float16 score is widened to
    float64 exactly, from an array, a Series, a pandas Float32 or
    categorical column, a masked array, a 0-d array or a numpy value in a
    list alike, and its type is kept in the second array. Wider floats are
    rounded to float64 here.

    Everything else is refused here, before any arithmetic. That covers
    shapes other than one score per item, which used to come back as NaN
    bounds or as the wrong item count, and values that are not numbers,
    which used to raise a bare TypeError from numpy or, for numeric
    strings, be read as numbers. Nothing is flattened or converted from
    text, since either would mean guessing what the caller meant. The
    caller's data are never written to.
    """
    if isinstance(values, pd.DataFrame):
        raise ValueError(
            f"{name} must be one-dimensional, one score per item, got a "
            f"DataFrame of shape {values.shape}. Pass the one column that "
            f"holds the scores, such as df['score']"
        )
    values = _through_buffer(values)
    if isinstance(values, np.ma.MaskedArray):
        mask = np.ma.getmaskarray(values)
        values = np.asarray(values.data)
        if mask.any():
            # As numpy values of their own type, which astype(object)
            # would widen to Python floats.
            values = (
                np.array(list(values), dtype=object) if values.ndim == 1
                else values.astype(object)
            )
            values[mask] = None
    if isinstance(values, pd.Series):
        held = getattr(values.dtype, "numpy_dtype", values.dtype)
        if isinstance(values.dtype, pd.CategoricalDtype):
            held = values.dtype.categories.dtype
        if _is_narrow(held):
            arr = values.to_numpy(dtype=held, na_value=np.nan)
        else:
            arr = values.to_numpy()
    elif isinstance(values, np.ndarray):
        arr = values
    else:
        arr = np.asarray(values, dtype=object)

    if arr.ndim == 0 and isinstance(values, Iterator):
        # numpy wraps a generator or an iterator whole, as one object, but
        # it is not one value. The label functions read one once. Scores
        # take the four types the docstrings name.
        raise ValueError(
            f"{name} must be a list, tuple, 1-D array or pandas Series, one "
            f"score per item, got {_a_kind(type(values).__name__)}. Read it "
            f"into a list first, for example with list()"
        )
    if arr.ndim == 0 and isinstance(values, MappingView):
        # numpy wraps a dict view whole too, and it holds many values.
        raise ValueError(
            f"{name} must be a list, tuple, 1-D array or pandas Series, one "
            f"score per item, got a dict view, {type(values).__name__}. "
            f"{_dict_view_advice(values)}"
        )
    if arr.ndim == 0:
        raise ValueError(
            f"{name} must be one-dimensional, one score per item, got a "
            f"single value of type {type(values).__name__}. Pass a list or "
            f"array with one score for each item"
        )
    if arr.ndim != 1:
        raise ValueError(
            f"{name} must be one-dimensional, one score per item, got an "
            f"array of shape {arr.shape}. Reduce each item to one score "
            f"before the call, since nothing here can tell which axis holds "
            f"the items"
        )

    kind = arr.dtype.kind
    if kind in "biuf":
        widths = None
        if _is_narrow(arr.dtype):
            widths = np.full(arr.size, arr.dtype.itemsize, dtype=np.int8)
        return np.asarray(arr, dtype=float), widths
    if kind in "US":
        _refuse_string(name, arr[0], 0)
    if kind != "O":
        raise ValueError(
            f"{name} must be numbers, got an array of dtype {arr.dtype}. "
            f"Pass real numbers, one per item"
        )
    # A list of plain numbers is the common case. Checking the set of types
    # runs at C speed, and only a mixed list pays for the slower walks below.
    # The last one finds and names the first bad item.
    types = set(map(type, arr))
    if any(issubclass(t, np.ndarray) for t in types):
        # A score held in a 0-d array is read as the value it holds, and a
        # masked one as missing, the way the label functions read a label.
        # An array of one or more dimensions stays, for the walk to refuse.
        held = np.empty(arr.size, dtype=object)
        for position, value in enumerate(arr):
            held[position] = _held_label(value)
        arr = held
        types = set(map(type, arr))
    widths = None
    if any(_is_narrow_scalar(t) for t in types):
        widths = np.fromiter(
            (_width(type(value)) for value in arr), dtype=np.int8,
            count=arr.size,
        )
    if all(issubclass(t, _PLAIN_NUMBERS) for t in types):
        try:
            return arr.astype(float), widths
        except OverflowError:
            # A Python int past the largest float. The walk below names it.
            pass
    out = np.empty(arr.size, dtype=float)
    for position, value in enumerate(arr):
        out[position] = _one_score(value, position, name)
    return out, widths


def _scores_copy(values, name: str) -> np.ndarray:
    """A copy of the scores that ``_read_scores`` reads as it reads them.

    audit reads each system once and passes the copy to score_ci and the
    compare functions, so those calls must see the type each score was
    stored in. Scores with no float32 or float16 in them come back as
    float64. Scores all of one narrow type come back in that type, which
    holds them exactly. A mix, such as a list of float32 values and plain
    floats, comes back as an object array of float32 or float16 values and
    Python floats. Each kind is a new array.
    """
    x, widths = _read_scores(values, name)
    if widths is None:
        return np.array(x, dtype=float, copy=True)
    sizes = np.unique(widths)
    kinds = dict(_NARROW_TYPES)
    if sizes.size == 1:
        return x.astype(kinds[int(sizes[0])])
    out = np.empty(x.size, dtype=object)
    for position, (value, size) in enumerate(zip(x.tolist(), widths.tolist())):
        out[position] = kinds[size](value) if size in kinds else value
    return out


def _dict_view_advice(view) -> str:
    """What to pass in place of a dict view, by the kind of view.

    list(...) of a values view is the scores. list(...) of a keys view is
    the keys, which whole-number item ids would pass as scores, and of an
    items view it is (key, score) pairs. Both are sent to the values.
    """
    order = "in the dict's own order, so check that this is the item order"
    if isinstance(view, KeysView):
        return (
            "It holds the dict's keys, such as item ids, and no scores. Pass "
            "list(...) of the dict's values() instead. That reads the scores "
            f"{order}"
        )
    if isinstance(view, ItemsView):
        return (
            "It holds (key, score) pairs, one per item. Pass list(...) of the "
            f"dict's values() instead. That reads the scores {order}"
        )
    return f"Pass list(...) of it instead. That reads it {order}"


# Types that convert to float exactly as numpy would, with no checks needed.
_PLAIN_NUMBERS = (bool, int, float, np.bool_, np.integer, np.floating)


def _one_score(value, position: int, name: str) -> float:
    """One element of an object array as a float, or a ValueError.

    ``_read_scores`` has already read a score held in a 0-d array as the
    value it holds, and noted the type of each float32 or float16 one. A
    float32 or float16 score is read as stored here, since float() widens
    it exactly, so it keeps the storage bound of its type.
    """
    if value is None or value is pd.NA:
        return float("nan")
    if isinstance(value, (bool, np.bool_)):
        return float(value)
    if isinstance(value, numbers.Real) and not isinstance(value, np.complexfloating):
        try:
            return float(value)
        except OverflowError:
            raise ValueError(
                f"{name} must be small enough to compute with in floating "
                f"point, got a number too large for a float at position "
                f"{position}. Divide the scores by a constant and scale the "
                f"result back"
            ) from None
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (str, bytes)):
        _refuse_string(name, value, position)
    nested = isinstance(value, (list, tuple, pd.Series)) or (
        isinstance(value, np.ndarray) and value.ndim > 0
    )
    if nested:
        raise ValueError(
            f"{name} must be one-dimensional, one score per item, got a "
            f"nested sequence at position {position}, "
            f"{_a_kind(type(value).__name__)} of length {len(value)}. Reduce "
            f"each item to one score before the call"
        )
    raise ValueError(
        f"{name} must be numbers, got a value of type {type(value).__name__} "
        f"at position {position}. Pass one real number per item"
    )


def _refuse_string(name: str, value, position: int) -> None:
    if isinstance(value, np.generic):
        # np.str_('0') would print with its numpy wrapper.
        value = value.item()
    raise ValueError(
        f"{name} must be numbers, got the string {value!r} at position "
        f"{position}. Strings are never read as scores, '1' included, so "
        f"convert the column to numbers first, for example with "
        f"pd.to_numeric, and check that each label meant what you think"
    )


def _refuse_bootstrap(
    x: np.ndarray, binary: bool, stored: Optional[np.ndarray] = None
) -> None:
    """Refuse the samples a percentile bootstrap cannot measure.

    One score, or scores that are all the same, resample to the same mean
    every time. The interval then has width zero, which reads as a mean
    known exactly. That is the opposite of what the data show. Scores that
    differ only by floating-point rounding count as all the same. See
    ``_differ_only_by_rounding``. ``x`` holds one value per score, from
    ``_one_value_per_score``, and ``stored`` the scores as stored, which
    set the size of the rounding. It defaults to ``x``.
    """
    stored = x if stored is None else stored
    if binary:
        fix = (
            "Use method='wilson', which 'auto' already picks for 0/1 data "
            "and which gives a real interval here"
        )
    else:
        fix = "Score more items, and check that the scorer is not returning a constant"
    if len(x) < 2:
        raise InsufficientDataError(
            f"scores must hold at least 2 items for a bootstrap interval, got "
            f"{len(x)}. Every resample of one item is that item, so the "
            f"interval would have width zero and say nothing about sampling "
            f"error. {fix}"
        )
    if _differ_only_by_rounding(x, stored):
        raise InsufficientDataError(
            f"scores must vary for a bootstrap interval, got {len(x)} scores "
            f"{_all_the_same(x, stored)}. Every resample then has the same mean, "
            f"so the interval would have width zero and say nothing about "
            f"sampling error. {fix}"
        )


# A spread of at most this many units in the last place (ulps) of the
# largest operand is floating-point rounding, and it is treated as no
# spread. The count comes from the worst case for one subtraction of two
# decimals. Storing a decimal as a float moves it by at most half an ulp of
# itself, so each operand is off by at most half an ulp of the largest
# operand M. Their difference is at most 2M in size, and rounding it adds at
# most half an ulp of 2M, which is one ulp of M. One computed difference is
# then within 2 ulps of M of its decimal value, and two differences whose
# decimal values agree are within 4 ulps of M of each other.
#
# Scores given as float32 or float16 are read as stored, and these float64
# rules apply to them as to any scores. Storage in the narrow type adds a
# second, larger allowance, which ``_storage_bounds`` sets for each score.
_ROUNDING_ULPS = 4


def _storage_bounds(x: np.ndarray, widths) -> Optional[np.ndarray]:
    """The most storage in float32 or float16 could have moved each score.

    Half a unit in the last place of its own type for a float32 or float16
    score that is not a whole number, since storing a number rounds it to
    the nearest value the type holds. Zero for a whole number, which is
    taken as exact, and for every wider score, which keeps the float64
    rules alone. The unit is the gap to the next value away from zero, the
    larger of the two at a power of two. None when every bound is zero.
    """
    if widths is None:
        return None
    bounds = np.zeros(x.size)
    for size, kind in _NARROW_TYPES:
        held = widths == size
        if not held.any():
            continue
        values = x[held]
        split = np.isfinite(values) & (values != np.floor(values))
        if not split.any():
            continue
        gap = np.spacing(np.abs(values[split]).astype(kind)).astype(np.float64)
        part = np.zeros(values.size)
        part[split] = gap / 2
        bounds[held] = part
    return bounds if bounds.any() else None


def _mean_of(bounds) -> Optional[float]:
    """The mean of the storage bounds, or None when there are none."""
    return None if bounds is None else float(np.mean(bounds))


def _one_value_per_score(x: np.ndarray, widths) -> np.ndarray:
    """The scores with every two that are one score made one value.

    Two stored values of one narrow type are one score when they are equal.
    A narrow value and a wider value are one score when the wider value
    stored in the narrow type gives the narrow value, so a float32 0.1 and
    a float64 0.1 in one list are one score. ``_same_score_values`` has the
    rule. The tests for scores that are all the same read these values.
    The arithmetic reads the scores as stored.
    """
    if widths is None:
        return x
    return _same_score_values(x, widths)[0]


def _tied_items(x, x_widths, y, y_widths) -> Optional[np.ndarray]:
    """True on each item where a and b give the same score.

    Equal stored values are the same score. A narrow value and a wider one
    are the same score when the wider value stored in the narrow type gives
    the narrow value, so a float32 0.1 against a float64 0.1 is a tie,
    though as stored they differ by 1.5e-9. None when neither side holds a
    float32 or float16 score, and the float64 rules alone apply.
    """
    if x_widths is None and y_widths is None:
        return None
    wide = np.full(x.size, 8, dtype=np.int8)
    x_widths = wide if x_widths is None else x_widths
    y_widths = wide if y_widths is None else y_widths
    tied = x == y
    for size, kind in _NARROW_TYPES:
        for narrow, other, n_width, o_width in (
            (x, y, x_widths, y_widths), (y, x, y_widths, x_widths)
        ):
            pick = (n_width == size) & (o_width > size)
            if not pick.any():
                continue
            with np.errstate(over="ignore", invalid="ignore"):
                cast = other[pick].astype(kind).astype(np.float64)
            tied[pick] |= np.isfinite(cast) & (cast == narrow[pick])
    return tied


def _item_bounds(x, x_widths, y, y_widths, tied) -> Optional[np.ndarray]:
    """The storage bound of each paired difference, or None for none.

    Each difference can be off by the bounds of both its scores, added. An
    item where a and b give the same score has a difference of exactly
    zero, so its bound is zero.
    """
    bx = _storage_bounds(x, x_widths)
    by = _storage_bounds(y, y_widths)
    if bx is None and by is None:
        return None
    bounds = (0.0 if bx is None else bx) + (0.0 if by is None else by)
    bounds = np.where(tied, 0.0, bounds)
    return bounds if bounds.any() else None


def _differ_only_by_rounding(
    values: np.ndarray, *operands: np.ndarray, bounds=None
) -> bool:
    """True when ``values`` spread by no more than the rounding of their operands.

    ``operands`` are the raw numbers the values came from. For one sample
    of scores that is the scores themselves. For paired differences it is
    both systems' scores, since each difference carries up to about one ulp
    of the larger operand. Equal values always count. This is a tolerance
    on how floats store decimals, and it sets no statistical threshold. A
    real spread of 1e-12 on values near 1 is about 4500 ulps and passes.

    ``bounds``, when given, is the storage bound of each value, as for the
    differences of float32 scores. The values then count as one when some
    one number lies within each value's bound of it, up to the float64
    rule, which is when the largest value less its bound sits no more than
    the tolerance above the smallest value plus its bound. With no bounds
    that is the spread test above.

    The arithmetic is on Python floats, so a spread too large for a float
    comes out as inf, with no warning, and counts as a spread.
    """
    largest = _largest(*operands)
    if bounds is None:
        spread = float(np.max(values)) - float(np.min(values))
    else:
        spread = float(np.max(values - bounds)) - float(np.min(values + bounds))
    return spread <= _ROUNDING_ULPS * math.ulp(largest)


def _grouped_sizes(values, bounds, tolerance):
    """For values sorted from the smallest, where each group starts.

    A value joins the current group when some one number lies within its
    storage bound and within the bound of every value already in the
    group, up to ``tolerance``. Otherwise it opens a new group. With no
    bounds a value joins when it sits no more than the tolerance above the
    first value of the group, so no group spans more than the tolerance.
    Returns the index of the value that opened each value's group. One
    pass, for the signed-rank path, where n is never large.
    """
    opener = np.empty(len(values), dtype=np.intp)
    start = top = None
    for position, (value, bound) in enumerate(zip(values, bounds)):
        if start is None or (value - bound) - top > tolerance:
            start, top = position, value + bound
        else:
            top = min(top, value + bound)
        opener[position] = start
    return opener


def _distinct_up_to_rounding(
    values: np.ndarray, *operands: np.ndarray, bounds=None
) -> int:
    """How many distinct non-zero values, with rounding read as no spread.

    The rule of ``_differ_only_by_rounding`` applied value by value. A value
    within the tolerance of zero is zero. Sorted values are grouped from
    the smallest up by ``_grouped_sizes``, so with no storage bounds no
    group spans more than the tolerance. Exact values with no rounding
    between them count as they always did. With ``bounds``, equal values
    take the largest bound among them.
    """
    largest = _largest(*operands)
    tolerance = _ROUNDING_ULPS * math.ulp(largest)
    values = np.asarray(values, dtype=float)
    if bounds is None:
        values = np.unique(values)
        kept = np.abs(values) > tolerance
        values, widest = values[kept], np.zeros(int(kept.sum()))
    else:
        values, where = np.unique(values, return_inverse=True)
        widest = np.zeros(values.size)
        np.maximum.at(widest, where.ravel(), bounds)
        kept = np.abs(values) > tolerance
        values, widest = values[kept], widest[kept]
    if values.size == 0:
        return 0
    opener = _grouped_sizes(values.tolist(), widest.tolist(), tolerance)
    return int(np.unique(opener).size)


def _rounding_tolerance(*operands: np.ndarray) -> float:
    """The largest gap ``_differ_only_by_rounding`` reads as rounding.

    _ROUNDING_ULPS ulps of the largest operand in size. A value this close
    to zero is a tie.
    """
    largest = _largest(*operands)
    return _ROUNDING_ULPS * math.ulp(largest)


# A mean, or a difference of two means, within this many ulps of the largest
# score is zero up to rounding. The count is larger than _ROUNDING_ULPS
# since a mean also carries the rounding of its sum. numpy adds in blocks of
# 128, so a score passes through at most 24 additions in its block and one
# more each time the number of items doubles past that. Each addition is off
# by at most half an ulp of the sum so far. Added up, a resampled difference
# that is zero in decimal comes out within 64 ulps of the largest score at
# 1,000 items and within 100 at a billion. Those are worst cases. Over
# 395,000 resampled differences that are zero in whole numbers, scaled by
# eight factors such as 1/10, 1/3 and 0.07, the largest came out at 3 ulps,
# and the mean of up to three million equal scores at 6 ulps from the score.
_RESAMPLED_ULPS = 64


def _zero_up_to_rounding(means, *operands: np.ndarray, bounds=None):
    """``means`` with every value that is zero up to rounding set to zero.

    The one rule for a mean or a difference of means, resampled or not.
    ``operands`` are the scores behind it. Scores in whole points resample to
    exact zeros. The same scores in tenths gave about 1e-17 in their place,
    so a percentile bound cleared zero, the p-value missed every resample
    that ties with zero, and the verdict depended on the unit. Every value
    further from zero than _RESAMPLED_ULPS ulps of the largest score comes
    back as it is. For scores near 1 that is 1.4e-14, so a real difference
    of 1e-12 is kept. Takes one number or an array and returns the same.

    ``bounds`` is the mean storage bound of the scores behind each mean,
    one number or one per mean, for scores given as float32 or float16. A
    mean of stored values is off from the mean of the numbers stored by at
    most that much, so a mean no larger than it, plus the float64
    allowance, is zero too. A mean further from zero is kept, so a real
    difference larger than the rounding in the scores it averages stays.
    """
    tolerance = _RESAMPLED_ULPS * math.ulp(_largest(*operands))
    if bounds is not None:
        tolerance = tolerance + bounds
    if np.ndim(means) == 0:
        return 0.0 if abs(means) <= tolerance else float(means)
    return np.where(np.abs(means) <= tolerance, 0.0, means)


def _largest(*operands: np.ndarray) -> float:
    """The largest score in size across ``operands``."""
    return max(float(np.max(np.abs(o))) for o in operands)


def _ties_up_to_rounding(
    values: np.ndarray, *operands: np.ndarray, bounds=None, with_bounds=False
):
    """``values`` with rounding read as no difference, for ranking them.

    The rule of ``_differ_only_by_rounding`` applied to each value's size.
    A value within the tolerance of zero becomes zero. The other sizes are
    grouped from the smallest up, as ``_distinct_up_to_rounding`` groups
    values, and each value takes the size that opens its group, with its
    own sign. So 0.1 + 0.2 - 0.3 is a tie, and two decimal differences of
    0.1 that landed on neighbouring floats share a rank. A value moves by
    at most the tolerance. Exact values with no rounding between them come
    back unchanged. ``operands`` are the raw numbers the values came from.

    ``bounds`` is the storage bound of each value, for differences of
    float32 or float16 scores. Sizes then share a group when their bounds
    overlap, so 0.7 - 0.6 and 0.3 - 0.2 in float32 share a rank as whole
    points do. A difference is a tie only by the rule above, since two
    different stored values are two different scores. With
    ``with_bounds`` the largest bound in each value's group comes back as
    well, the most its snapped size can be off.
    """
    tolerance = _rounding_tolerance(*operands)
    values = np.asarray(values, dtype=float)
    sizes = np.abs(values)
    widths = np.zeros_like(sizes) if bounds is None else np.asarray(bounds, float)
    snapped = np.zeros_like(sizes)
    widest = np.zeros_like(sizes)
    order = np.argsort(sizes, kind="stable")
    order = order[sizes[order] > tolerance]
    # One pass over the values in order of size. The signed-rank path that
    # reads this builds n^2 Walsh averages, so n is never large here.
    opener = _grouped_sizes(
        sizes[order].tolist(), widths[order].tolist(), tolerance
    )
    snapped[order] = sizes[order][opener]
    if with_bounds:
        top = np.zeros(order.size)
        np.maximum.at(top, opener, widths[order])
        widest[order] = top[opener]
    signed = np.where(values < 0, -snapped, snapped)
    return (signed, widest) if with_bounds else signed


def _all_the_same(values: np.ndarray, *operands: np.ndarray,
                  stored_as: str = "") -> str:
    """How a refusal describes values that count as all the same.

    ``operands`` are the same as for ``_differ_only_by_rounding``.
    ``stored_as`` names the narrow types the scores came in, such as
    "float32", when their storage bounds were read. A spread wider than
    the float64 rule allows is then put down to that storage.
    """
    spread = float(np.max(values)) - float(np.min(values))
    if spread == 0:
        return f"that are all {values[0]:g}"
    largest = _largest(*operands)
    if stored_as and spread > _ROUNDING_ULPS * math.ulp(largest):
        return (
            f"that differ only by floating-point rounding, all within "
            f"{spread:.3g} of {values[0]:g}. Storing the scores as "
            f"{stored_as} can move each by about that much, so the gap "
            f"carries no spread"
        )
    return (
        f"that differ only by floating-point rounding, all within "
        f"{spread:.3g} of {values[0]:g}. A gap that small is rounding error "
        f"in numbers as large as {largest:g}, so it carries no spread"
    )


def _stored_as(*widths) -> str:
    """The narrow types among ``widths``, such as "float32", or ""."""
    present = set()
    for sizes in widths:
        if sizes is not None:
            present.update(int(size) for size in np.unique(sizes))
    names = [np.dtype(kind).name for size, kind in _NARROW_TYPES
             if size in present]
    return " and ".join(names)


def _refuse_overflow(name: str, data: tuple, *results) -> None:
    """Refuse an estimate or bound that came out NaN or infinite.

    Every input was finite, so a non-finite result means the arithmetic
    overflowed. Scores near 1e308 do it in the sum, and scores near 1e154
    do it in the variance. A NaN bound fails every comparison with zero,
    so an interval built on one would read as a result.
    """
    values = np.asarray(results, dtype=float)
    if np.all(np.isfinite(values)):
        return
    largest = _largest(*data)
    shown = "nan" if np.isnan(values).any() else "inf"
    raise ValueError(
        f"{name} must be small enough to compute with in floating point, got "
        f"values as large as {largest:.3g}. The arithmetic overflowed and an "
        f"estimate or bound came out as {shown}, so there is no result to "
        f"report. Divide the scores by a constant and scale the result back"
    )


def _refuse_underflow(name: str, what: str) -> None:
    """Refuse scores that vary but whose variance rounds to exactly zero.

    Scores near 1e-170 do this. Their squared deviations fall below the
    smallest float, so a t interval built on them would have width zero
    around a mean that is not known exactly.
    """
    raise ValueError(
        f"{name} must vary by enough for the variance to be represented in "
        f"floating point, got {what} varying but with a variance that rounds "
        f"to zero. Multiply the scores by a constant and scale the result "
        f"back"
    )


def _check_finite(x: np.ndarray, name: str) -> None:
    """Refuse NaN and infinite scores.

    A missing score carried into a mean gives NaN bounds. A NaN bound fails
    every comparison with zero, so an interval built on one reads as clearing
    zero when nothing was measured at all.
    """
    # audit's copy of scores that mix float32 values with plain floats is
    # an object array.
    bad = ~np.isfinite(np.asarray(x, dtype=float))
    if not bad.any():
        return
    count = int(bad.sum())
    where = int(np.argmax(bad))
    if count == 1:
        raise ValueError(
            f"{name} must be finite numbers, got 1 missing or infinite value, "
            f"at position {where}. Drop or fill that item before computing an "
            f"interval"
        )
    raise ValueError(
        f"{name} must be finite numbers, got {count} missing or infinite "
        f"values, the first at position {where}. Drop or fill those items "
        f"before computing an interval"
    )


def _is_binary(x: np.ndarray) -> bool:
    """True when every value is 0 or 1."""
    return bool(np.all((x == 0) | (x == 1)))


def _refuse_wilson(x: np.ndarray) -> None:
    """Refuse scores that are not 0 or 1.

    Wilson counts passes. On other scores the count came from truncating
    the sum, so ten scores of 0.99 were read as 9 passes in 10 and the
    interval came out 0.596 to 0.982 beside a printed mean of 0.990.
    """
    bad = x[~((x == 0) | (x == 1))][0]
    raise ValueError(
        f"the wilson method is an interval on a pass rate, and these scores "
        f"are not all 0 or 1. The first that is neither is {bad:g}. Wilson "
        f"counts passes, so on scores like these it returns an interval for "
        f"a different number from the mean printed beside it. Use "
        f"method='bootstrap' for the interval on a mean, which 'auto' "
        f"already picks for scores that are not 0/1"
    )


def _refuse_t(
    x: np.ndarray, binary: bool, stored: Optional[np.ndarray] = None
) -> None:
    """Refuse the three inputs the t interval gets wrong.

    All three are checked before any arithmetic, since each one otherwise
    comes back as numbers. They run in this order, and the order decides
    which message an input gets.

    0/1 data is checked first. That covers all passes and all fails, which
    ``auto`` also reads as 0/1, and a single pass or fail. The message names
    Wilson, which works at one item.

    A single score that is not 0 or 1 is checked second, so ``[3.0]`` is
    told it is one score.

    Continuous scores that are all the same are checked last, so
    ``[3.0] * 10`` is told it has no spread. Checking this before the single
    score would send a caller with one score looking for a constant scorer.
    Scores that differ only by floating-point rounding count as all the
    same, by the rule the bootstrap uses (``_differ_only_by_rounding``).
    ``x`` and ``stored`` are as for ``_refuse_bootstrap``.
    """
    stored = x if stored is None else stored
    if binary:
        if np.all(x == x[0]):
            raise ValueError(
                f"the t method is for continuous scores, and these scores "
                f"are all {int(x[0])}. That is 0/1 data with no spread, so "
                f"the t interval would have a width of zero and claim the "
                f"rate is known exactly. Use method='wilson', which 'auto' "
                f"already picks for 0/1 data"
            )
        raise ValueError(
            "the t method is for continuous scores, and these are all 0 or "
            "1. A t interval on a pass rate can run past 0% or 100%, which "
            "is the error the Wilson interval exists to avoid. Use "
            "method='wilson', which 'auto' already picks for 0/1 data"
        )
    if len(x) < 2:
        raise InsufficientDataError(
            f"the t method needs at least 2 items to estimate a variance, "
            f"got {len(x)}. One score has no spread to measure, so no "
            f"interval can be put around it. method='bootstrap' refuses it "
            f"for the same reason. Score more items"
        )
    if np.all(x == x[0]):
        raise InsufficientDataError(
            f"the t method needs scores that vary, and all {len(x)} of these "
            f"are {x[0]:g}. With no spread the t interval has width zero, "
            f"which claims {len(x)} observations fixed the mean exactly. "
            f"method='bootstrap' refuses it for the same reason. Check that "
            f"the scorer is not returning a constant"
        )
    # The rule the bootstrap minimum uses, so the two methods refuse the
    # same data. A spread of rounding error is no spread.
    if _differ_only_by_rounding(x, stored):
        raise InsufficientDataError(
            f"the t method needs scores that vary, got {len(x)} scores "
            f"{_all_the_same(x, stored)}. With no spread the t interval has width "
            f"zero, which claims {len(x)} observations fixed the mean "
            f"exactly. method='bootstrap' refuses it for the same reason. "
            f"Check that the scorer is not returning a constant"
        )


def _wilson(k: int, n: int, confidence: float) -> tuple[float, float]:
    """Wilson score interval for a proportion.

        (p + z^2/2n  +/-  z * sqrt( p(1-p)/n + z^2/4n^2 )) / (1 + z^2/n)

    At k = 0 the lower bound is exactly 0, and at k = n the upper bound is
    exactly 1, since the margin then equals the gap to the end. Those two
    bounds are set directly. The float arithmetic left them as
    0.0000000000000028 and 0.9999999999999999, which the clip does not
    move, and a summary printed every digit. The other bounds are clipped
    to [0, 1], which the algebra keeps them inside on its own.
    """
    p = k / n
    z = _stats.norm.ppf(1 - (1 - confidence) / 2)
    z2 = z * z
    denom = 1 + z2 / n
    centre = (p + z2 / (2 * n)) / denom
    margin = (z / denom) * np.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    lo = 0.0 if k == 0 else float(np.clip(centre - margin, 0.0, 1.0))
    hi = 1.0 if k == n else float(np.clip(centre + margin, 0.0, 1.0))
    return lo, hi


def _bootstrap_mean(
    x: np.ndarray, confidence: float, n_boot: int, seed: Optional[int],
    bounds: Optional[np.ndarray] = None,
) -> tuple[float, float]:
    """Percentile bootstrap of the mean.

    Vectorised over resamples. ``_resample_means`` draws the index matrix
    and takes the row means. A mean that is zero up to rounding is zero.
    With storage ``bounds``, each resample's mean bound comes from the
    same index matrix as its mean.
    """
    rng = np.random.default_rng(seed)
    if bounds is None:
        means = _zero_up_to_rounding(_resample_means(x, n_boot, rng), x)
        return _percentile_ci(means, confidence, x)
    means, spread = _resample_means(x, n_boot, rng, bounds=bounds)
    means = _zero_up_to_rounding(means, x, bounds=spread)
    return _percentile_ci(means, confidence, x, bounds=spread)


def _percentile_ci(
    boot: np.ndarray, confidence: float, *operands: np.ndarray, bounds=None
) -> tuple[float, float]:
    """The percentile interval of resampled means, or differences of means.

    A percentile can fall between two resamples, and one midway between
    equal steps either side of zero is zero up to rounding. So each bound
    goes through ``_zero_up_to_rounding`` with the scores behind it, as the
    resamples themselves already have.

    ``bounds`` is the storage bound of each resample's mean. A percentile
    is then held to the same blend of the bounds of the two resamples it
    falls between as it takes of their means. A resample already read as
    zero adds no bound, and equal resamples take the largest bound among
    them, so the result does not hang on how ties were sorted.
    """
    alpha = 1 - confidence
    lo = float(np.percentile(boot, 100 * alpha / 2))
    hi = float(np.percentile(boot, 100 * (1 - alpha / 2)))
    if bounds is None:
        return (
            _zero_up_to_rounding(lo, *operands),
            _zero_up_to_rounding(hi, *operands),
        )
    held = _percentile_bounds(boot, bounds, (alpha / 2, 1 - alpha / 2))
    return (
        _zero_up_to_rounding(lo, *operands, bounds=held[0]),
        _zero_up_to_rounding(hi, *operands, bounds=held[1]),
    )


def _percentile_bounds(boot: np.ndarray, bounds: np.ndarray, shares) -> list:
    """The storage bound of each percentile of ``boot``, by linear blending.

    np.percentile takes the value at position q * (n - 1) of the sorted
    resamples, blending the two either side of it. The bound blends their
    bounds the same way.
    """
    values, where = np.unique(boot, return_inverse=True)
    widest = np.zeros(values.size)
    np.maximum.at(widest, where.ravel(), np.where(boot == 0, 0.0, bounds))
    ordered = widest[np.searchsorted(values, np.sort(boot))]
    last = boot.size - 1
    held = []
    for share in shares:
        place = share * last
        below = min(int(math.floor(place)), last)
        above = min(below + 1, last)
        part = place - below
        held.append((1 - part) * ordered[below] + part * ordered[above])
    return held


# The most index cells one bootstrap draw may hold. Each cell costs 8 bytes
# for the index and 8 more for the value gathered through it, so this is
# about 270 MB at its peak. The default 10,000 resamples reach it at about
# 1,700 items, and a million items with one draw needed 74.5 GiB for the
# index alone.
_DRAW_BUDGET = 2**24


def _resample_means(values: np.ndarray, n_boot: int, rng, bounds=None):
    """The mean of each of ``n_boot`` bootstrap resamples of ``values``.

    With ``bounds``, one storage bound per value, it returns the means and
    the mean bound of each resample, both read through the same index
    matrix, so the bound belongs to the very items its mean averages.

    One ``rng.integers(0, n, size=(n_boot, n))`` call draws every resample,
    and the means are the row means. When that matrix would hold more than
    _DRAW_BUDGET cells it is drawn in blocks of rows instead, each block one
    call of the same form, one after another from the same generator. Every
    size that fits the budget takes the single draw, so its results are
    what they were. numpy draws bounded integers in the same order whether
    the rows come in one call or several, so the blocks give the same
    resamples as one draw would, where one draw fits in memory at all.
    Blocks are not resamples, and every resample in a block is computed in
    one pass.
    """
    n = values.size
    if n_boot * n <= _DRAW_BUDGET:
        idx = rng.integers(0, n, size=(n_boot, n))
        if bounds is None:
            return values[idx].mean(axis=1)
        means = values[idx].mean(axis=1)
        return means, bounds[idx].mean(axis=1)
    rows = max(1, _DRAW_BUDGET // n)
    means = np.empty(n_boot)
    spread = None if bounds is None else np.empty(n_boot)
    for start in range(0, n_boot, rows):
        stop = min(start + rows, n_boot)
        idx = rng.integers(0, n, size=(stop - start, n))
        means[start:stop] = values[idx].mean(axis=1)
        if spread is not None:
            spread[start:stop] = bounds[idx].mean(axis=1)
    return means if spread is None else (means, spread)
