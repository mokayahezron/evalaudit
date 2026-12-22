"""Return types for evalaudit.

Every public function returns one of these. Each carries the numbers and a
``summary()`` that states, in plain English, what the numbers do and do not
support. The summary is the point of the library. statsmodels already
computes McNemar, but nothing tells a product manager their result does not
hold.
"""

from __future__ import annotations

import array as _array
import html as _html
import math
import numbers
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, fields
from decimal import (
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    DivisionByZero,
    InvalidOperation,
    Overflow,
    localcontext,
)
from fractions import Fraction
from typing import Optional

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------
# How numbers are shown
#
# The structured fields keep full precision. These decide only what a
# summary prints, and one rule runs through all of them. Rounding must not
# move a number onto a line the reader judges it by. Zero is such a line
# for every figure, and 0% and 100% are for every share. A bound adds the
# line its verdict reads, such as 50% for position or 0.667 for alpha. A
# point estimate does not, since no verdict reads it against that line.
# --------------------------------------------------------------------------

def _figure(x: float, places: int, scale: int = 0, lines=()) -> str:
    """x times 10**scale at fixed decimal places, with more where needed.

    A value that rounds onto a line it is not on gets more places. Zero is
    always a line. ``lines`` adds others, in the units of x. _parted_from
    gives the figure for one line. Near several lines at once the one with
    the most places is printed, since it keeps off all of them. A value
    exactly on a line prints at the fixed places, and so does one with no
    digits past them, such as 0.6 beside 0.59996. Zero prints with no minus
    sign.

    A figure that would take more than _MOST_PLACES decimal places prints in
    scientific notation, by _written_out, so 1e-300 is 1e-300.
    """
    x = float(x)
    if x == 0:
        x = 0.0
    if not np.isfinite(x):
        return f"{x}"
    factor = 10**scale
    shown = round(x * factor, places)
    parted = [
        _parted_from(x, float(line), places, scale)
        for line in (0.0, *lines)
        if x != line and shown == round(float(line) * factor, places)
    ]
    text = f"{x * factor:.{places}f}"
    if parted and Decimal(repr(x)).scaleb(scale) != Decimal(text):
        return max(parted, key=lambda figure: figure[0])[1]
    return text


def _parted_from(x: float, line: float, places: int, scale: int) -> tuple:
    """x beside a line it rounds onto, as the places it takes and the text.

    The fewest places past ``places`` that part the two are found first. A
    line that prints in full there, such as 0 or 0.667, takes the gap to two
    significant figures, with trailing zeros trimmed. So 0.00004 at three
    places is 0.00004, and -0.00004 keeps its minus sign. The gap is taken
    in floats, which is exact this close to the line. It is rounded and
    added in decimal arithmetic in _RATE_CONTEXT, as _rate does.

    A line with more digits than that is a worked-out figure, such as the
    lower end of an interval. It has digits past the gap, and adding it would
    print them as digits of x. So x is rounded at the fewest places that part
    the two. The line beside x prints to the same places, and 0.78954199
    beside 0.79001779 reads 0.7895 beside 0.7900.
    """
    with localcontext(_RATE_CONTEXT):
        value = Decimal(repr(x)).scaleb(scale)
        base = Decimal(repr(line)).scaleb(scale)
        at = places + 1
        while Decimal(f"{value:.{at}f}") == Decimal(f"{base:.{at}f}"):
            at += 1
        if at <= _MOST_PLACES and Decimal(f"{base:.{at}f}") != base:
            return at, f"{value:.{at}f}"
        gap = _two_figures(Decimal(x - line)).scaleb(scale)
        return -gap.as_tuple().exponent, _written_out(base + gap)


# The most decimal places a figure is written out with. 8.3e-17 still
# prints as 0.000000000000000083. Scores of 1e-300 printed three hundred
# digits for each figure.
_MOST_PLACES = 20


def _written_out(value: Decimal) -> str:
    """A decimal written out in full, with trailing zeros trimmed.

    Past _MOST_PLACES decimal places it is written in scientific notation
    instead, with the digits it carries and trailing zeros trimmed, so
    2.5E-300 prints as 2.5e-300. It never prints a nonzero value as zero.
    """
    text = _trimmed(format(value, "f"))
    places = len(text.partition(".")[2])
    if places <= _MOST_PLACES:
        return text
    mantissa, _, exponent = format(value, "e").partition("e")
    return f"{_trimmed(mantissa)}e{int(exponent)}"


def _trimmed(text: str) -> str:
    """A number written out in full, with trailing zeros trimmed.

    A number in scientific notation is left as it is, since the zeros at the
    end of its exponent are not trailing zeros.
    """
    if "." in text and "e" not in text:
        text = text.rstrip("0").rstrip(".")
    return text


def _pct(x: float, lines=()) -> str:
    """A share as a percentage to one decimal place, such as 58.0%.

    Only exactly 0 and 1 print as 0.0% and 100.0%. A share of 0.9998 prints
    as 99.98%, and a bound of -0.00004 as -0.004%. ``lines`` adds a line
    the verdict reads, such as a half.
    """
    return _figure(x, 1, scale=2, lines=(1.0, -1.0, *lines)) + "%"


def _num(x: float, lines=(), places: int = 3) -> str:
    """A statistic to three decimal places, such as alpha 0.712.

    A nonzero value never prints as 0.000, and none prints on a line in
    ``lines`` that it is not on.
    """
    return _figure(x, places, lines=lines)


def _signed(x: float, lines=(), places: int = 3) -> str:
    """As _num, with a plus sign on anything that is not negative."""
    text = _num(x, lines, places)
    return text if text.startswith("-") else "+" + text


def _agree(x: float, lines=()) -> str:
    """Alpha or kappa to three places. 1 is perfect agreement, the end of
    the scale, so 0.9998 prints as 0.9998 and not as 1.000."""
    return _num(x, (1.0, *lines))


def _line_as_given(line: float) -> str:
    """A line set for alpha, with the digits it was given, up to six places.

    Three places or more, so 0.7 prints as 0.700 and 0.7125 as 0.7125. A
    figure read against 0.7125 beside a line printed as 0.713 could sit on
    the wrong side of it. A line worked out by the caller, such as 2 / 3,
    prints at six places. None prints on 0, 0.667, 0.800 or 1 unless it is
    on it.
    """
    text = _figure(line, 6, lines=(1.0, _ALPHA_FLOOR, _ALPHA_RELIABLE))
    if "e" in text:
        return text
    whole, _, places = text.partition(".")
    return f"{whole}.{places.rstrip('0').ljust(3, '0')}"


def _odds(x: float, lines=()) -> str:
    """An odds ratio to two places. A bound passes (1.0,), the line its
    verdict reads."""
    return _num(x, lines, places=2)


# Below this a p-value prints as p<0.0001. At four places it would print
# as p=0.0000, which reads as zero.
_P_FLOOR = 0.0001


def _p_value(p: float, confidence: Optional[float] = None) -> str:
    """A p-value as p=0.0123, or as p<0.0001 when it is smaller.

    An exact 0 is an underflow and prints as p<0.0001 too. Given the
    confidence level, a p-value that would round onto 1 - confidence gets
    more figures, so the side of the level it falls on shows.
    """
    if p < _P_FLOOR:
        return "p<0.0001"
    lines = () if confidence is None else (_complement(confidence),)
    return "p=" + _figure(p, 4, lines=lines)


def _complement(confidence: float) -> float:
    """1 - confidence, worked out in decimal so 0.95 gives 0.05 exactly."""
    with localcontext(_RATE_CONTEXT):
        return float(1 - _level_decimal(confidence))


def _complement_fraction(confidence: float) -> Fraction:
    """1 - confidence, exactly, as the decimal the level was written as.

    So 0.95 gives 1/20 and 0.9 gives 1/10. The small-sample minimums in
    compare hold exact counts against it. A smallest p-value that lands
    exactly on the level, such as 2 / 20 at 90%, then equals it and is
    refused, since a test rejects only below the level. Read in float
    arithmetic, the level could sit a hair to either side of such a value.
    The level is read the way _complement reads it, so the two never
    differ on what the level is.
    """
    return 1 - Fraction(_level_decimal(confidence))


def _rejects(p_value: float, confidence: float) -> bool:
    """Whether a test with this p-value rejects at ``confidence``.

    A test rejects when its p-value is below 1 - confidence, and a p-value
    equal to it does not. The p-value is a float, so one equal to the level
    is stored as the float nearest the level. It is held against that same
    float, _complement, and reads as equal. In float arithmetic 1 - 0.95 is
    0.050000000000000044, which read a p-value of exactly 0.05 as below
    it. Held against the exact fraction, it would err at some levels too.
    The float nearest 0.03 is a hair under 3/100, so at 97% a p-value of
    exactly 0.03 would read as below the level. A NaN p-value does not
    reject.
    """
    return bool(p_value < _complement(confidence))


def _level(confidence: float) -> str:
    """A confidence level as a percentage, exactly as given.

    0.95 prints 95%, 0.975 prints 97.5% and 0.999 prints 99.9%. Rounding to
    a whole percent printed 0.999 as 100%, which no interval has. The level
    is the shortest decimal that reads back as the same float, scaled in
    decimal arithmetic so 0.975 picks up no float noise.
    """
    with localcontext(_RATE_CONTEXT):
        return _decimal_percent(_level_decimal(confidence).scaleb(2))


def _level_decimal(confidence) -> Decimal:
    """The level as the shortest decimal its own float type reads back as.

    A Python float, and any other number, is read as a float64, so it prints
    exactly as given. A numpy float16 or float32 is read as the shortest
    decimal its own type prints, so np.float32(0.95) is 0.95. As a float64
    it is 0.949999988079071, and the summary printed 94.9999988079071%.
    Scores, ratings and labels are read as stored, and only the level is
    read this way, since it is a setting the caller typed.
    """
    if isinstance(confidence, (np.float16, np.float32)):
        return Decimal(str(confidence))
    return Decimal(repr(float(confidence)))


# --------------------------------------------------------------------------
# Markdown
# --------------------------------------------------------------------------

# Every line break str.splitlines knows. Inside inserted text one would end
# a paragraph or start a block, so each becomes a space.
_LINE_BREAK = re.compile(r"\r\n|[\n\r\v\f\x1c\x1d\x1e\x85  ]")

# Markup anywhere in a line, in CommonMark or in GitHub's tables and
# strikethrough.
_ALWAYS_MARKUP = frozenset("\\`*[]|~")

# An entity or a numeric character reference, which a renderer replaces.
_ENTITY = re.compile(r"&#?[A-Za-z0-9]+;")

# A digit run and the delimiter that makes it an ordered list item.
_ORDERED_ITEM = re.compile(r"^(\d{1,9})([.)])")


def _markdown(text, block: bool = False) -> str:
    """Text from the client's data, made to render as itself in Markdown.

    System names, slice labels, rater ids and the claim reach the report as
    they were typed. Line breaks become spaces, and the ends are trimmed,
    since Markdown drops them anyway. A backslash goes in front of each
    character that would act as markup, which CommonMark reads as that
    character. Some are markup only in some places, and those are escaped
    only there, so ordinary prose stays readable in the raw text.

    An underscore between two letters or digits opens no emphasis, so
    effect_of_interest is left alone. A < opens a tag or an autolink only
    before a letter, /, ! or ?, or before a digit in an email address, so
    p<0.0001 is left alone. A # matters at the start of a word, where it can
    open or close a heading. ``block`` is for text that starts its own
    paragraph, where a leading >, -, + or "1." would start a quote or a
    list.
    """
    text = _LINE_BREAK.sub(" ", str(text)).strip()
    out = []
    for i, ch in enumerate(text):
        before = text[i - 1] if i else ""
        after = text[i + 1] if i + 1 < len(text) else ""
        if ch in _ALWAYS_MARKUP:
            escape = True
        elif ch == "_":
            escape = not (before.isalnum() and after.isalnum())
        elif ch == "<":
            word = text[i + 1:].split(maxsplit=1)[0] if after.strip() else ""
            escape = bool(after.strip()) and (
                not after.isdigit() or ">" in word
            )
        elif ch == "&":
            escape = _ENTITY.match(text, i) is not None
        elif ch == "#":
            escape = not before or before.isspace() or before == "#"
        elif ch == ">":
            escape = i == 0
        else:
            escape = False
        out.append("\\" + ch if escape else ch)
    escaped = "".join(out)
    if block:
        if escaped[:1] in ("-", "+"):
            escaped = "\\" + escaped
        escaped = _ORDERED_ITEM.sub(r"\1\\\2", escaped)
    return escaped


def _plural(word: str, n: int) -> str:
    return word if n == 1 else word + "s"


def _escape(text: str) -> str:
    """HTML escape for a text node.

    System names, slice labels and rater ids come out of the client's
    spreadsheet and land in the report. They are data, not markup.
    """
    return _html.escape(str(text), quote=False)


class InsufficientDataError(ValueError):
    """The data are valid, but too few or too uniform for this statistic.

    Raised when a method cannot say anything about sampling error on the
    data it was given. One item has no spread to resample. Every score the
    same gives a bootstrap that never moves. It is a ValueError, so code
    that already catches ValueError keeps working. ``audit`` catches this
    one class to report the check as unanswerable instead of stopping.
    """


def _check_n_boot(n_boot, allow_zero: bool = False) -> int:
    """Refuse a resample count that is not a whole number of resamples.

    ``allow_zero`` is for the functions where 0 means "no interval". A bool
    is refused even though Python counts it as an int, since True is far
    more likely a slip than a request for one resample.

    Each message opens with the rule and the value given, then says what to
    pass instead. Only one opening is worded as in 0.6.0. That is "n_boot
    must be at least 1, got N", which rater_agreement raised there. In
    0.6.0, audit and bradley_terry said "n_boot must not be negative", and
    this says that 0 means no interval instead. The opening for a value
    that is not a whole number is new in 0.7.0, since 0.6.0 had no such
    check. The floor audit sets for the tails of an interval is a separate
    check in audit.
    """
    if isinstance(n_boot, (bool, np.bool_)) or not isinstance(
        n_boot, (int, np.integer)
    ):
        raise ValueError(
            f"n_boot must be a whole number, got {n_boot!r}. Pass the "
            f"resample count as an int, such as 1000"
        )
    floor = 0 if allow_zero else 1
    if n_boot < floor:
        if allow_zero:
            raise ValueError(
                f"n_boot must be 0 for no interval or a positive whole "
                f"number, got {n_boot}. Pass 0 to skip the interval, or a "
                f"resample count such as 1000"
            )
        raise ValueError(
            f"n_boot must be at least 1, got {n_boot}. Pass a resample "
            f"count such as 1000"
        )
    return int(n_boot)


def _check_confidence(confidence) -> float:
    """The confidence level, checked, or a ValueError.

    Every public function that takes a level calls this one check. The type
    is checked before the range, so a string such as '0.95' gets a sentence
    and not a TypeError from the comparison. The level comes back as a plain
    Python float whatever number type it was given as, since numpy and scipy
    refuse a Fraction or a Decimal with a TypeError. A float32 or float16
    level is read as the shortest decimal its own type prints, so
    np.float32(0.95) is 0.95 and the summary prints 95% rather than
    94.9999988079071%. A Fraction, a Decimal, or a numpy float of another
    width, such as float64, is read as the nearest float.

    The range is checked on that float, since it is what every interval is
    built from. A Fraction so close to 1 that its nearest float is 1.0 is
    refused. The message for a number out of range starts
    "confidence must be in (0, 1), got", as it has since 0.6.0, since
    callers match on it. A Python int or float prints there as given, so
    True stays True. An int too large for a float prints as inf, or as -inf
    when it is negative, since that is the value it was read as. Any other
    type prints as the float it was read as.
    """
    if not isinstance(confidence, (numbers.Real, Decimal)):
        raise ValueError(
            f"confidence must be in (0, 1), got "
            f"{_plain_label(confidence)!r}, which is not a number. Pass the "
            f"level as a number, such as 0.95"
        )
    if isinstance(confidence, (np.float16, np.float32)):
        level = float(str(confidence))
    else:
        try:
            level = float(confidence)
        except OverflowError:
            # An int or a Fraction past the largest float.
            level = math.inf if confidence > 0 else -math.inf
        except ValueError:
            # A signalling NaN Decimal has no float.
            level = math.nan
    if not 0 < level < 1:
        plain = isinstance(confidence, float) or (
            isinstance(confidence, int) and math.isfinite(level)
        )
        raise ValueError(
            f"confidence must be in (0, 1), got "
            f"{confidence if plain else level}"
        )
    return level


def _check_seed(seed) -> None:
    """Pass None, a non-negative whole number or a numpy seed object.

    Anything else is a ValueError. Every public function that takes a seed
    calls this one check, whether or not it resamples. numpy refused a
    negative seed or a float in its own words, and only when something
    resampled, so a call that never resampled took them silently. A bool is
    refused, since True is far more likely a slip than a request for seed 1,
    and so is a list. A numpy SeedSequence, BitGenerator or Generator goes
    to numpy as it is.
    """
    if seed is None or isinstance(
        seed, (np.random.SeedSequence, np.random.BitGenerator, np.random.Generator)
    ):
        return
    if (
        isinstance(seed, (bool, np.bool_))
        or not isinstance(seed, (int, np.integer))
        or seed < 0
    ):
        raise ValueError(
            f"seed must be None or a non-negative whole number, got "
            f"{_plain_label(seed)!r}. Pass an int such as 0 for results that "
            f"reproduce, or None for fresh resamples on every run"
        )


def _check_unique_columns(frame: pd.DataFrame, columns, name: str) -> None:
    """Refuse a frame that holds a required column more than once.

    Selecting a name the frame holds twice gives a frame where every later
    step expects one column, and pandas then failed deep inside with an
    error that named neither the column nor the cause.
    """
    held = list(frame.columns)
    for column in columns:
        count = held.count(column)
        if count > 1:
            extra = "the extra one" if count == 2 else "the extra ones"
            raise ValueError(
                f"{name} has {count} columns named {column!r}. Each required "
                f"column must appear once, since nothing here can tell which "
                f"copy to read. Drop or rename {extra}"
            )


def _min_tail_resamples(confidence: float) -> int:
    """The fewest resamples that put at least one in each tail.

    A percentile interval at ``confidence`` cuts (1 - confidence) / 2 of
    the resamples off each end. Below 2 / (1 - confidence) resamples that is
    less than one, and the bounds are the most extreme resamples drawn. The
    complement is taken in decimal, so 0.9 needs 20 and not 21.
    """
    return int(np.ceil(2 / _complement(confidence)))


def _thin_tails(n_boot: int, confidence: float) -> str:
    """The sentence for an interval whose tails hold less than one resample.

    Empty when no resample was drawn or there are enough. A summary adds it
    only when it prints an interval.
    """
    need = _min_tail_resamples(confidence)
    if not n_boot or n_boot >= need:
        return ""
    leave = "leaves" if n_boot == 1 else "leave"
    conf = _level(confidence)
    advice = (
        f"Use at least {need} resamples, and 1000 or more for anything you "
        f"report." if need < 1000 else
        f"Use at least {need} resamples, and more for anything you report."
    )
    return (
        f" {n_boot} {_plural('resample', n_boot)} {leave} fewer than one in "
        f"each tail of {_a(conf)} interval, so the bounds sit at or near the "
        f"most extreme resamples drawn and do not estimate {_a(conf)} "
        f"interval. {advice}"
    )


def _a_kind(kind: str) -> str:
    """A type name with its article, such as "an enumerate" or "a map".

    A name that opens with a, e, i or o takes "an", as in "an islice" and
    "an OrderedDict". So does a name that opens with "nd", as numpy's
    ndarray, ndenumerate and ndindex do, since "nd" is said "en-dee". Every
    other name takes "a". That includes a name that opens with u, such as
    UserDict, since those mostly open with a "you" sound.
    """
    vowel = kind[:1].lower() in ("a", "e", "i", "o")
    return f"{'an' if vowel or kind[:2].lower() == 'nd' else 'a'} {kind}"


def _is_record(value) -> bool:
    """True for a numpy record, one value with named fields."""
    return isinstance(value, np.void) and value.dtype.names is not None


def _with_fields(dtype) -> str:
    """The fields of a record type, for a message.

    "with fields 'a' and 'b'", "with the field 'a'", or "with no fields"
    for a record type such as np.dtype([]) that has none.
    """
    names = [repr(field) for field in dtype.names]
    if not names:
        return "with no fields"
    if len(names) == 1:
        return f"with the field {names[0]}"
    return f"with fields {_join(names)}"


# Containers whose items cannot each be one label. A tuple can, so it is
# not here.
_NOT_ONE_LABEL = (list, dict, set, frozenset, np.ndarray, pd.Series, pd.DataFrame)


def _as_labels(values, name: str) -> np.ndarray:
    """One label per item as a new 1-D object array, or a ValueError.

    Lists, tuples, 1-D arrays, pandas Series and other ordered iterables
    are accepted. A pandas index is ignored, so labels line up by position.
    An iterator is read once, here, so no later check can use it up. Each
    label is kept as given, and a tuple stays one label. A label held in a
    0-d array is read as the value it holds. A float32 or float16 label is
    read as stored, and it keeps its type as a numpy value, whether it
    comes in an array, a Series, a pandas Float32 or categorical column, a
    masked array, an array.array, a memoryview or a list. So the rule for
    matching labels of different types can tell what each was stored as.
    See ``_same_scores``. A masked entry of a numpy masked array is read
    as None, a missing label, whatever value sits under the mask. The
    caller's data are never written to.

    Refused, each with ``name`` in the message, before anything is counted.
    A DataFrame, which Python reads as its column names. A dict or other
    mapping, which Python reads as its keys. A set, which has no order, so
    it cannot say which item a label belongs to. A single value, a string
    included, since "xyxy" would otherwise be four labels. Bytes, a
    bytearray and a memoryview of bytes are single values too, since Python
    reads b"xy" as the numbers 120 and 121. An array with more than one dimension,
    or a label that is itself a list, array or mapping, since nothing here
    can tell which axis holds the items. An array of numpy records, or a
    label that is one record, since nothing here can tell which field holds
    the label.
    """
    opening = f"{name} must be one-dimensional, one label per item, got"
    kind = type(values).__name__
    values = _through_buffer(values, labels=True)
    if isinstance(values, pd.DataFrame):
        raise ValueError(
            f"{opening} a DataFrame of shape {values.shape}. Pass the one "
            f"column that holds the labels, such as df['label']"
        )
    if isinstance(values, Mapping):
        raise ValueError(
            f"{opening} {_a_kind(kind)}. Python reads a mapping as its keys, "
            f"which are not the labels. Pass the labels in item order, as a "
            f"list or as pd.Series(mapping)"
        )
    if isinstance(values, (set, frozenset)):
        raise ValueError(
            f"{opening} {_a_kind(kind)}. A set has no order, so it cannot say "
            f"which item each label belongs to. Pass a list in item order"
        )
    single = (
        f"{opening} a single value of type {kind}. Pass a list or array with "
        f"one label for each item"
    )
    if (
        isinstance(values, (str, bytes, bytearray, memoryview))
        or np.isscalar(values)
        or (isinstance(values, np.ndarray) and values.ndim == 0)
    ):
        raise ValueError(single)
    if isinstance(values, np.ndarray) and values.dtype.names is not None:
        # Each item is a record with named fields, and its mask is a record
        # too, so nothing here can tell which field holds the label.
        fields = values.dtype.names
        if not fields:
            advice = (
                "It holds no labels, so pass a list or array with one label "
                "for each item"
            )
        elif len(fields) == 1:
            advice = f"Pass the labels in that field, {name}[{fields[0]!r}]"
        else:
            advice = (
                f"Pass the one field that holds the labels, such as "
                f"{name}[{fields[0]!r}]"
            )
        raise ValueError(
            f"{opening} an array of records {_with_fields(values.dtype)}. "
            f"{advice}"
        )

    # float32 and float16 labels keep their type, which astype(object)
    # would drop by widening each to a Python float.
    if isinstance(values, pd.Series):
        labels = _typed_column(values)
    elif isinstance(values, np.ma.MaskedArray):
        # np.asarray drops the mask, which would read the values under it
        # as labels.
        labels = _typed_objects(np.asarray(values))
        labels[np.ma.getmaskarray(values)] = None
    elif isinstance(values, np.ndarray):
        labels = _typed_objects(values)
    else:
        try:
            items = iter(values)
        except TypeError:
            raise ValueError(single) from None
        items = list(items)
        # One element at a time, so a tuple stays one label. Handing numpy
        # the list would read equal-length tuples as rows of a 2-D array.
        labels = np.empty(len(items), dtype=object)
        for position, item in enumerate(items):
            labels[position] = item

    if labels.ndim != 1:
        raise ValueError(
            f"{opening} an array of shape {labels.shape}. Nothing here can "
            f"tell which axis holds the items, so pass one label per item"
        )
    # Checking the set of types runs at C speed, so only labels that hold
    # an array, a container or a record pay for the walks below.
    kinds = set(map(type, labels))
    if any(issubclass(t, np.ndarray) for t in kinds):
        for position, label in enumerate(labels):
            labels[position] = _held_label(label)
        kinds = set(map(type, labels))
    if any(issubclass(t, _NOT_ONE_LABEL + (np.void,)) for t in kinds):
        found = next(
            (
                (k, v) for k, v in enumerate(labels)
                if isinstance(v, _NOT_ONE_LABEL) or _is_record(v)
            ),
            None,
        )
        if found is not None:
            position, inner = found
            if _is_record(inner):
                raise ValueError(
                    f"{opening} a numpy record {_with_fields(inner.dtype)} "
                    f"at position {position}. Give each item one label"
                )
            # len() raises a TypeError on a 0-d array, which holds one value.
            unsized = isinstance(inner, np.ndarray) and inner.ndim == 0
            length = 1 if unsized else len(inner)
            raise ValueError(
                f"{opening} {_a_kind(type(inner).__name__)} of length {length} "
                f"at position {position}. Give each item one label"
            )
    return labels


def _held_label(label):
    """The value a 0-d array holds, None for a masked entry, or the label.

    A masked entry of a numpy masked array is np.ma.masked, a 0-d array, so
    it is read as missing here. An array with one or more dimensions comes
    back as it is, for the caller to refuse by name. So does the record a
    0-d record array holds, masked or not, since a record's mask is a
    record too and cannot say whether the item is missing. An object array
    that holds itself, directly or through another, comes back as a 0-d
    array.
    """
    opened = set()
    while (
        isinstance(label, np.ndarray) and label.ndim == 0
        and id(label) not in opened
    ):
        opened.add(id(label))
        if label.dtype.names is not None:
            return np.asarray(label)[()]
        if np.ma.getmaskarray(label).any():
            return None
        label = np.asarray(label)[()]
    return label


def _is_narrow(dtype) -> bool:
    """True for float32 and float16, the float types narrower than float64.

    A pandas dtype such as Float32 is read by the numpy type it holds.
    """
    dtype = getattr(dtype, "numpy_dtype", dtype)
    return isinstance(dtype, np.dtype) and dtype.kind == "f" and dtype.itemsize < 8


def _is_narrow_scalar(kind: type) -> bool:
    """True for the numpy scalar types float32 and float16."""
    return issubclass(kind, np.floating) and _is_narrow(np.dtype(kind))


# The narrow float types by their size in bytes, narrowest first.
_NARROW_TYPES = ((2, np.float16), (4, np.float32))

# The size every other number is read at. A Python float, a float64, an
# integer and a wider float all count as wider than float32.
_WIDE = 8


def _through_buffer(values, labels: bool = False):
    """An array.array or a memoryview as the numpy array it holds.

    The buffer protocol carries the type, so array.array('f') and a
    memoryview of a float32 array come back as float32 arrays. Read item
    by item, each value was a Python float and its type was lost. A buffer
    numpy cannot read, such as array.array('u'), comes back as it is. So
    does a memoryview of bytes when ``labels`` is set, since the label
    readers refuse b"xy" as one value and not the numbers 120 and 121.
    Anything else comes back as it is.
    """
    if isinstance(values, memoryview):
        if labels and values.format in ("B", "b", "c"):
            return values
    elif not isinstance(values, _array.array):
        return values
    try:
        return np.asarray(values)
    except (TypeError, ValueError, NotImplementedError):
        return values


def _typed_objects(values: np.ndarray) -> np.ndarray:
    """A new object array of ``values``, with each narrow value typed.

    astype(object) turns each float32 or float16 value into a Python float,
    which drops the type it was stored in. Here a 1-D float32 or float16
    array gives numpy values of that type instead, with the same stored
    numbers. Any other array gives what astype(object) gives.
    """
    if values.ndim == 1 and _is_narrow(values.dtype):
        return np.array(list(values), dtype=object)
    return values.astype(object)


def _typed_column(column: pd.Series) -> np.ndarray:
    """The values of a Series as a new object array, read as stored.

    A float32 or float16 column, a pandas Float32 column and a categorical
    column with float32 categories give numpy values of that type, with
    NaN of that type for a missing value. Any other column gives what
    to_numpy(dtype=object) gives.
    """
    held = getattr(column.dtype, "numpy_dtype", column.dtype)
    if isinstance(column.dtype, pd.CategoricalDtype):
        held = column.dtype.categories.dtype
    if _is_narrow(held):
        return _typed_objects(column.to_numpy(dtype=held, na_value=np.nan))
    return column.to_numpy(dtype=object, copy=True)


def _is_number_kind(kind: type) -> bool:
    """True for a type of real number other than a bool."""
    return issubclass(kind, numbers.Real) and not issubclass(kind, (bool, np.bool_))


def _width(kind: type) -> int:
    """The size a number of this type is stored at, by the rule below."""
    return np.dtype(kind).itemsize if _is_narrow_scalar(kind) else _WIDE


def _same_score_values(values: np.ndarray, widths: np.ndarray):
    """Each value that is the same score as a narrower value, made that value.

    ``values`` are float64 numbers as stored, and ``widths`` says what each
    was stored as, 2 for float16, 4 for float32 and 8 for anything wider.
    A narrow value and a wider value are the same score when the wider
    value cast to the narrow type gives the narrow value. So 0.7 given as a
    float64 is the float32 0.7 in the same data, though as stored they
    differ by 1.2e-8. Every wider value that casts to a narrow value
    present in ``values`` becomes that value. So two float64 values that
    cast to one float32 value present, such as 0.1 and 0.10000000149011612
    beside a float32 0.1, become one score, and with no such float32 value
    they stay two. Two values stored in the same narrow type are the same
    score only when they are equal, since rounding to a type gives one
    value for each number. The narrowest type is matched first. Returns the
    values and the widths after matching, new arrays when anything moved.
    """
    out, width = values, widths
    for size, kind in _NARROW_TYPES:
        anchors = np.unique(values[widths == size])
        wider = np.flatnonzero(width > size)
        if anchors.size == 0 or wider.size == 0:
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            cast = values[wider].astype(kind).astype(np.float64)
        hit = np.isfinite(cast) & np.isin(cast, anchors)
        if not hit.any():
            continue
        if out is values:
            out, width = values.copy(), widths.copy()
        out[wider[hit]] = cast[hit]
        width[wider[hit]] = size
    return out, width


def _as_float(value) -> float:
    """A real number as a float, inf for an int too large for one."""
    try:
        return float(value)
    except OverflowError:
        return math.inf if value > 0 else -math.inf


def _same_scores(values: np.ndarray) -> np.ndarray:
    """Labels or ratings with the numbers that are one score made one value.

    Every value is read as stored, and a float32 or float16 value keeps its
    numpy type. Where an object array mixes narrow numbers with wider ones,
    each wider number that is the same score as a narrow value in the
    array, by the rule of ``_same_score_values``, is replaced by that
    narrow value. So two wider numbers that cast to one narrow value in
    the array become one label. Then equal labels are one label and the
    float64 rule reads the rest. Any other array, and an object array
    whose numbers are all of one width, comes back as it is.
    """
    if values.dtype != object or values.size == 0:
        return values
    kinds = set(map(type, values))
    if not any(_is_narrow_scalar(kind) for kind in kinds):
        return values
    widths_present = {_width(kind) for kind in kinds if _is_number_kind(kind)}
    if len(widths_present) < 2:
        return values
    where = np.flatnonzero(np.fromiter(
        (_is_number_kind(type(v)) for v in values), dtype=bool, count=values.size
    ))
    numbers_in = values[where]
    stored = np.array([_as_float(v) for v in numbers_in], dtype=np.float64)
    widths = np.array([_width(type(v)) for v in numbers_in], dtype=np.int8)
    same, width = _same_score_values(stored, widths)
    moved = np.flatnonzero(width != widths)
    if moved.size == 0:
        return values
    out = values.copy()
    kind_of = dict(_NARROW_TYPES)
    for position in moved.tolist():
        out[where[position]] = kind_of[int(width[position])](same[position])
    return out


# Stands in for every missing index label, so two missing labels compare
# equal and hash alike. NaN never equals itself, and pd.NA has no truth
# value, so neither can be compared as it is.
_MISSING_LABEL = object()


def _index_labels(index) -> np.ndarray:
    """An index as a 1-D object array, with every missing label the same.

    Nullable dtypes such as Int64 and Float64 come out as plain Python
    values, so they compare with a numpy index holding the same labels. A
    MultiIndex label is a tuple, and a missing value inside it is replaced
    the same way, so (nan, 0) on one side is the same label as (nan, 0) on
    the other.
    """
    labels = np.asarray(index.to_numpy(dtype=object), dtype=object).copy()
    labels[np.asarray(pd.isna(labels), dtype=bool)] = _MISSING_LABEL
    if any(issubclass(t, tuple) for t in set(map(type, labels))):
        for position, label in enumerate(labels):
            labels[position] = _same_missing(label)
    return labels


def _same_missing(label):
    """A label with every missing value inside a tuple made the same."""
    if isinstance(label, tuple):
        return tuple(_same_missing(part) for part in label)
    if pd.api.types.is_scalar(label) and pd.isna(label):
        return _MISSING_LABEL
    return label


def _may_hold_row_numbers(index) -> bool:
    """True for an unnamed integer index, which can hold row numbers.

    Sorting or filtering a frame keeps its row numbers as the index, in
    another order or with gaps. Integer item ids look the same. An index
    set from a column of ids carries the column's name, so it is not one of
    these.
    """
    return index.name is None and pd.api.types.is_integer_dtype(index.dtype)


def _counts_positions(index) -> bool:
    """True for an index that numbers the positions and names no item.

    That is the RangeIndex from 0 in steps of 1 with no name that pandas
    gives a Series built without an index, and any unnamed integer index
    equal to it, such as the one left when a frame is sorted by a column
    and then by its index.
    """
    return _may_hold_row_numbers(index) and index.equals(
        pd.RangeIndex(len(index))
    )


def _check_same_order(a, b, name_a: str = "a", name_b: str = "b",
                      opening: Optional[str] = None,
                      fix: Optional[str] = None,
                      b_is_ids: bool = False) -> None:
    """Refuse two pandas objects whose indexes put one label at two positions.

    Every function that pairs two inputs item by item pairs them by
    position and never aligns them on the index. Two Series indexed by item
    id, one with its rows in another order, would pair each item with some
    other item, and nothing in the numbers would show it. So when both
    inputs are pandas objects of the same length, the labels are compared
    position by position, and a label that both indexes hold at different
    positions is refused. Two missing labels count as the same label, and
    labels are compared by value, so an Int64 index and an int64 index
    holding the same labels in the same order pair as they are.

    Indexes that match, or that share no label, such as a default RangeIndex
    beside string ids, pair by position. So do indexes that differ only at
    positions holding labels the other index lacks, since every shared label
    then sits where the positions put it. A pandas object beside a list or
    an array pairs by position too.

    ``b_is_ids`` says that ``b`` names the item at each position, as
    item_ids does. A pandas Index given there holds the ids as its labels,
    so its values are compared with the index of ``a``, as a Series indexed
    by those values would be. That runs only when the index of ``a`` holds
    labels. The index pandas gives a Series built without one, a RangeIndex
    from 0 in steps of 1 with no name, numbers the positions and names no
    item, so it is not compared, and nor is an unnamed integer index equal
    to it. Any other unnamed integer index may hold row numbers or ids, and
    nothing here tells them apart. It is compared, and the message then
    says what to pass in each case. Anywhere else an Index holds the values
    that pair, such as labels or scores. Those say nothing about which item
    sits where, so an Index there pairs by position, as a list does.

    ``name_a`` and ``name_b`` name the two sides in the message. ``opening``
    replaces the clause before "got", and ``fix`` replaces the advice at the
    end.
    """
    pandas_types = (pd.Series, pd.DataFrame)
    ids_in_values = b_is_ids and isinstance(b, pd.Index)
    if not (
        isinstance(a, pandas_types)
        and (isinstance(b, pandas_types) or ids_in_values)
    ):
        return
    index_a = a.index
    if ids_in_values and _counts_positions(index_a):
        return
    index_b = b if ids_in_values else b.index
    if len(index_a) != len(index_b) or index_a.equals(index_b):
        return
    labels_a = _index_labels(index_a)
    labels_b = _index_labels(index_b)
    differs = np.flatnonzero(np.asarray(labels_a != labels_b, dtype=bool))
    if differs.size == 0:
        return
    held_a = set(labels_a.tolist())
    held_b = set(labels_b.tolist())
    first = next(
        (
            int(i) for i in differs
            if labels_a[i] in held_b or labels_b[i] in held_a
        ),
        None,
    )
    if first is None:
        return
    if opening is None:
        opening = f"{name_a} and {name_b} must list the items in the same order"
    if isinstance(a, pd.Series) and isinstance(b, pd.Series):
        kinds = "two pandas Series"
    else:
        kinds = f"a pandas {type(a).__name__} and a pandas {type(b).__name__}"
    # Counted by hashing, so labels of mixed types need no sort order, and
    # labels equal by value, such as 1 and 1.0, count as one.
    same_labels = Counter(labels_a.tolist()) == Counter(labels_b.tolist())
    if ids_in_values and same_labels:
        found = (
            f"{kinds}, and the index of {name_a} holds the same labels as "
            f"{name_b} in a different order"
        )
        advice = (
            f"Pass the ids in the order of {name_a}, such as {name_a}.index, "
            f"or reorder {name_a} with {name_a}.reindex({name_b})"
        )
    elif ids_in_values:
        found = (
            f"{kinds}, and the index of {name_a} shares labels with {name_b} "
            f"but holds them at different positions"
        )
        advice = (
            f"Keep the items both hold and line them up, for example with "
            f"shared = {name_a}.index.intersection({name_b}), then "
            f"{name_a}.loc[shared] with shared as {name_b}"
        )
        if not _may_hold_row_numbers(index_a):
            advice += (
                f". If the index of {name_a} is not an item id, pass its "
                f"values with .to_numpy()"
            )
    elif same_labels:
        found = (
            f"{kinds} whose indexes hold the same labels in a different order"
        )
        advice = (
            f"Align them first, for example with "
            f"{name_b}.reindex({name_a}.index), or sort both with sort_index()"
        )
    else:
        found = (
            f"{kinds} whose indexes share labels but hold them at different "
            f"positions"
        )
        advice = (
            f"Keep the items both hold and line them up, for example with "
            f"shared = {name_a}.index.intersection({name_b}.index), then "
            f"{name_a}.loc[shared] and {name_b}.loc[shared]. If the index is "
            f"not an item id, pass the values with .to_numpy()"
        )
    mispaired = "these would pair different items with each other"
    if ids_in_values and _may_hold_row_numbers(index_a):
        mispaired += f" if the index of {name_a} holds item ids"
        advice = (
            f"If the index of {name_a} holds row numbers, as it does after a "
            f"frame is sorted or filtered, it names no item, so pass the ids "
            f"as a list with list({name_b}). If it holds item ids, "
            f"{advice[0].lower()}{advice[1:]}"
        )
    shown_a = _plain_label(index_a[first])
    shown_b = _plain_label(index_b[first])
    raise ValueError(
        f"{opening}, got {found}. evalaudit pairs items by position and does "
        f"not align them on the index, so {mispaired}. The first mismatch is "
        f"at position {first}, with "
        f"{shown_a!r} in {name_a} and {shown_b!r} in {name_b}. "
        f"{advice if fix is None else fix}"
    )


def _plain_label(value):
    """A value read out of numpy or pandas as plain Python, for a message.

    np.int64(5) prints as 5 and np.str_('B') as 'B', where their reprs
    print the numpy type around them. A tuple is converted item by item. A
    numpy datetime or timedelta is left as it is, since .item() can turn
    one into a bare count of nanoseconds.
    """
    if isinstance(value, (np.datetime64, np.timedelta64)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if type(value) is tuple:
        return tuple(_plain_label(v) for v in value)
    return value


def _span(width: float, binary: bool) -> str:
    """How wide an interval is, as a summary prints it.

    Percentage points for 0/1 data and three decimals otherwise, with more
    figures where a nonzero width would print as zero.
    """
    if binary:
        points = _figure(width, 0, scale=2, lines=(1.0,))
        return f"{points} {_plural('point', float(points))}"
    return _num(width)


# --------------------------------------------------------------------------
# How results compare
#
# The dataclass decorator compares fields with ==, which raises on a frame
# and reads a NaN as unequal to its own pickle. The result classes take
# their == and hash from _Result, which reads the figures.
# --------------------------------------------------------------------------

_TABLES = (
    pd.DataFrame, pd.Series, pd.Index, np.ndarray,
    pd.api.extensions.ExtensionArray,
)
_NUMPY_TIMES = (np.datetime64, np.timedelta64)


def _same_figures(a, b) -> bool:
    """Whether two fields, or two cells of a table, hold the same figures.

    Numbers are compared by value, so 10 and 10.0 are the same. A numpy
    number is read as the Python number it holds, which is what its hash
    reads too. NaN beside NaN is the same figure, and NaN beside None is
    not. A numpy date or time span equals only another one, since numpy
    reads one second as equal to 1. Tuples, lists and dicts are compared
    part by part. Anything that raises when it is compared is unequal.
    """
    if a is b:
        return True
    try:
        if isinstance(a, _TABLES) or isinstance(b, _TABLES):
            return _same_table(a, b)
        for kind in (tuple, list):
            if isinstance(a, kind) and isinstance(b, kind):
                return len(a) == len(b) and all(map(_same_figures, a, b))
        if isinstance(a, dict) and isinstance(b, dict):
            return a.keys() == b.keys() and all(
                _same_figures(a[key], b[key]) for key in a
            )
        if isinstance(a, _NUMPY_TIMES) != isinstance(b, _NUMPY_TIMES):
            return False
        a, b = _plain_label(a), _plain_label(b)
        return bool(a == b) or bool(a != a and b != b)
    except Exception:
        return False


def _same_table(a, b) -> bool:
    """Whether two tables hold the same cells under the same labels.

    Both have to be frames, Series, indexes or arrays, and of one shape. Row
    and column labels count, and so does the order. The type a column is
    stored as does not, since it can change with the pandas version.
    """
    kind = next((k for k in _TABLES if isinstance(a, k)), None)
    if kind is None or not isinstance(b, kind) or a.shape != b.shape:
        return False
    if kind is pd.DataFrame:
        return (
            _same_cells(a.columns, b.columns) and _same_cells(a.index, b.index)
            and all(
                _same_cells(a.iloc[:, k], b.iloc[:, k])
                for k in range(a.shape[1])
            )
        )
    if kind is pd.Series and not _same_cells(a.index, b.index):
        return False
    return _same_cells(a, b)


def _same_cells(a, b) -> bool:
    """Whether two columns, indexes or arrays of one shape hold the same
    cells. A missing cell matches any other missing cell, since pandas
    stores None and NaN alike."""
    if a.dtype == b.dtype and isinstance(a.dtype, np.dtype) and (
        a.dtype.kind in "biuf"
    ):
        return np.array_equal(a, b, equal_nan=True)
    a = np.asarray(a, dtype=object).ravel()
    b = np.asarray(b, dtype=object).ravel()
    missing = pd.isna(a)
    if not np.array_equal(missing, pd.isna(b)):
        return False
    return all(map(_same_figures, a[~missing], b[~missing]))


def _hash_part(value):
    """What the hash of a result reads of one field.

    The field itself, with one stand-in for every NaN, whose own hash is
    different for each. None for a table or a list, which can be edited, and
    for a numpy date or time span, which can equal one held in another unit.
    """
    if isinstance(value, _NUMPY_TIMES):
        return None
    if isinstance(value, tuple):
        return tuple(map(_hash_part, value))
    try:
        hash(value)
        return "nan" if bool(value != value) else value
    except Exception:
        return None


class _Result:
    """How every result class, and AuditConfig, compares and hashes."""

    def __eq__(self, other):
        """Whether two results hold the same figures.

        Two results of one class are equal when every field is. Numbers are
        compared by value, and NaN beside NaN is the same figure. A table is
        compared cell by cell, with its row and column labels. The answer is
        always True or False. The comparison is exact, so two bootstrap runs
        without a seed are usually unequal.
        """
        if other.__class__ is not self.__class__:
            return NotImplemented
        return all(
            _same_figures(getattr(self, f.name), getattr(other, f.name))
            for f in fields(self)
        )

    def __hash__(self):
        """A hash of the figures. Equal results have equal hashes.

        It leaves out the tables, since a frame can be edited in place. So
        an edit to a table never moves the hash, and it can make two equal
        results unequal.
        """
        return hash(tuple(_hash_part(getattr(self, f.name)) for f in fields(self)))


# A bootstrap interval on fewer scores than this runs too narrow, and the
# summary says so. In examples/small_sample_bootstrap_study.py the 95%
# interval held the true mean of normal scores on 89.4% of samples at 10
# scores and 92.1% at 20, and of skewed scores on 85.9% and 89.8%.
_NARROW_BOOTSTRAP = 20


@dataclass(frozen=True, eq=False)
class ScoreCI(_Result):
    """Confidence interval on a single eval score.

    On fewer than 20 scores, the summary of a bootstrap interval says that
    it tends to run too narrow. The docstring of ``score_ci`` gives the
    measured coverage.

    ``n_boot`` is the number of resamples behind a bootstrap interval, and
    None for the Wilson and t intervals, which do not resample. When it is
    below 2 / (1 - ``confidence``), 40 at 95%, the summary says each tail
    of the interval holds fewer than one resample. It was added in 0.7.0 as
    the last field, with a default, so a result built the old way still
    works.
    """

    estimate: float
    ci_low: float
    ci_high: float
    n: int
    method: str
    binary: bool
    confidence: float = 0.95
    n_boot: Optional[int] = None

    @property
    def margin(self) -> float:
        """Half-width of the interval."""
        return (self.ci_high - self.ci_low) / 2

    @property
    def width(self) -> float:
        return self.ci_high - self.ci_low

    @property
    def has_interval(self) -> bool:
        """Whether both bounds are finite numbers."""
        return bool(np.isfinite(self.ci_low) and np.isfinite(self.ci_high))

    def summary(self) -> str:
        if not self.has_interval:
            return self._no_interval()
        conf = _level(self.confidence)
        if self.binary:
            head = (
                f"{_pct(self.estimate)} pass rate "
                f"({conf} CI: {_pct(self.ci_low)} to {_pct(self.ci_high)}, "
                f"n={self.n})."
            )
        else:
            head = (
                f"Mean score {_num(self.estimate)} "
                f"({conf} CI: {_num(self.ci_low)} to {_num(self.ci_high)}, "
                f"n={self.n})."
            )
        # The tail sentence follows the interval it is about.
        head += _thin_tails(self.n_boot, self.confidence)
        span = _span(self.width, self.binary)

        # One score's width says nothing about which differences are
        # resolved. A difference has its own interval, and a paired one is
        # often far narrower than either score's.
        tail = (
            f" The interval spans {span}. To compare this score with another, "
            f"read the interval on the difference, which compare_paired and "
            f"compare_independent report. Two score intervals that overlap do "
            f"not show the systems are level."
        )
        if self.n < 30:
            tail += (
                f" With only {self.n} {_plural('observation', self.n)} this "
                f"estimate is weak regardless of the point value."
            )
        if self.method == "bootstrap" and self.n < _NARROW_BOOTSTRAP:
            # The caution above is about the estimate. This one is about the
            # interval, which is narrower than its level claims.
            tail += (
                f" A bootstrap interval on fewer than {_NARROW_BOOTSTRAP} "
                f"scores tends to run too narrow, so it misses the true "
                f"{'pass rate' if self.binary else 'mean'} more often than "
                f"its {conf} level says."
            )
        return head + tail

    def _no_interval(self) -> str:
        """A bound is NaN or infinite. score_ci refuses those, so this is
        for results built some other way. Printing nan would read as a
        number."""
        if not np.isfinite(self.estimate):
            head = f"No score could be computed (n={self.n})."
        elif self.binary:
            head = f"{_pct(self.estimate)} pass rate with no interval (n={self.n})."
        else:
            head = f"Mean score {_num(self.estimate)} with no interval (n={self.n})."
        return head + (
            " A bound could not be computed, so this number has no measured "
            "uncertainty. Do not quote it as a result."
        )

    def __str__(self) -> str:  # pragma: no cover
        return self.summary()


# The test each comparison method reports beside its interval, as the
# summary names it when the two disagree about zero.
_TEST_NAMES = {
    "mcnemar": "McNemar's test",
    "bootstrap": "The bootstrap test on the same resamples",
    "wilcoxon": "The signed-rank test",
    "score": "The pooled two-proportion z test",
    "t": "Welch's t test",
}


def _parts_about_zero(comparison) -> bool:
    """Whether a comparison's interval and its own test disagree about zero.

    The one rule for ComparisonResult.summary() and the borderline finding
    in audit, so a report and the summary inside it never differ on it. The
    interval excludes zero when crosses_zero is False, and the test rejects
    when _rejects says so, which is when the p-value is below 1 -
    confidence. A p-value equal to it does not reject, and a NaN p-value
    does not either. A bootstrap p-value is exactly 0.05 when 2.5% of the
    resamples sit on the far side of zero, and that can happen at any
    sample size. The small-sample minimums in compare use the same strict
    rule.

    An interval that excludes zero beside an ``exact_p_value`` that does
    not reject counts as well, by the same rule. That is the score or
    bootstrap interval on 0/1 groups clearing zero where Fisher's exact
    test cannot back it, or the paired bootstrap interval where McNemar's
    exact test cannot. An interval that includes zero names no winner, so
    an exact p-value beside it changes nothing.
    """
    excludes = not comparison.crosses_zero
    if excludes != _rejects(comparison.p_value, comparison.confidence):
        return True
    return excludes and _exact_falls_short(comparison)


def _exact_falls_short(comparison) -> bool:
    """Whether the comparison carries an exact p-value that does not reject.

    A result without the field, or with None in it, carries none. Nor does
    one whose method has no exact test, as :func:`_exact_test` says.
    """
    exact = getattr(comparison, "exact_p_value", None)
    return (
        exact is not None
        and _exact_test(comparison) is not None
        and not _rejects(exact, comparison.confidence)
    )


def _parting_exact_test(comparison) -> Optional[str]:
    """The exact test that disagrees on a borderline margin, or None.

    For a comparison :func:`_parts_about_zero` picks out. When the interval
    and the method's own test part, that test is the one to name and this
    is None. When those two agree, the exact test is the one that does not
    back them. The summary and audit's borderline finding both read this,
    so the two name one test.
    """
    if (not comparison.crosses_zero) != _rejects(
        comparison.p_value, comparison.confidence
    ):
        return None
    return _exact_test(comparison)


# The exact test that checks a winner on 0/1 scores, keyed on (paired,
# method). compare_independent and compare_paired set ``exact_p_value``
# for these and leave it None for every other method.
_EXACT_TESTS = {
    (False, "score"): "Fisher's exact test",
    (False, "bootstrap"): "Fisher's exact test",
    (True, "bootstrap"): "McNemar's exact test",
}


def _exact_test(comparison) -> Optional[str]:
    """The exact test a comparison's ``exact_p_value`` belongs to, or None.

    Only 0/1 scores under the methods in _EXACT_TESTS have one. Welch's t
    and the signed-rank test refuse 0/1 scores. McNemar's own p-value is
    exact below 25 items that changed. From 25 to 1,000 its chi-square
    rejected only where the exact test did too, at the levels
    tests/test_compare.py checks, all of them 20% or under. The gap opens at
    a level of about 31%. A value set on any other result, such as
    one built by hand, is ignored.
    """
    if not getattr(comparison, "binary", False):
        return None
    return _EXACT_TESTS.get(
        (bool(getattr(comparison, "paired", False)),
         getattr(comparison, "method", None))
    )


@dataclass(frozen=True, eq=False)
class ComparisonResult(_Result):
    """Result of comparing two systems.

    Returned by both entry points. ``paired`` says which one produced it,
    since that is the difference that matters for reading the interval.
    The verdict in ``summary()`` reads the interval. When the method's own
    test disagrees with the interval about zero, the summary says so and
    calls the direction borderline. When the interval excludes zero, the
    system it names as higher is the one on the side of zero the interval
    sits on. With very few resamples the point estimate can fall on the
    other side, and the interval decides.

    ``n_boot`` is the number of resamples behind a bootstrap interval, and
    None for the other methods, which do not resample. When it is below
    2 / (1 - ``confidence``), 40 at 95%, the summary says each tail of the
    interval holds fewer than one resample. It was added in 0.7.0 after
    ``n_discordant``, with a default, so a result built the old way still
    works.

    ``exact_p_value`` is an exact test on the same 0/1 scores. It is
    Fisher's exact test for the score method and the bootstrap on
    independent groups, and McNemar's exact test for the bootstrap on
    pairs. It is None for the other methods. Those intervals rest on a
    large-sample approximation, and on small groups they clear zero more
    often than their level allows. When the interval clears zero and the
    exact test does not reject, the summary says so and calls the
    direction borderline. A value set on any other result is ignored. It
    was added in 0.7.0 after ``n_boot``, with a default.

    For the signed-rank method ``difference`` is the Hodges-Lehmann shift,
    the median of the pairwise averages of the per-item differences, and
    ``n`` counts only the items on which the two systems differ. The
    summary names the shift and says what ``n`` counts.
    """

    difference: float
    ci_low: float
    ci_high: float
    p_value: float
    n: int
    method: str
    binary: bool
    paired: bool
    confidence: float = 0.95
    n_discordant: Optional[int] = None
    n_boot: Optional[int] = None
    exact_p_value: Optional[float] = None

    @property
    def width(self) -> float:
        return self.ci_high - self.ci_low

    @property
    def has_interval(self) -> bool:
        """Whether both bounds are finite numbers."""
        return bool(np.isfinite(self.ci_low) and np.isfinite(self.ci_high))

    @property
    def crosses_zero(self) -> bool:
        """True unless the interval sits wholly on one side of zero.

        With a NaN or infinite bound there is no interval to exclude zero,
        so this is True, and an undefined interval never reads as a pass.
        A NaN fails every comparison, and the
        old test read a NaN interval as clearing zero.
        """
        if not self.has_interval:
            return True
        return self.ci_low <= 0.0 <= self.ci_high

    def summary(self) -> str:
        return self._summary("System A", "System B")

    def _summary(self, first: str, second: str) -> str:
        """The summary with ``first`` and ``second`` as the systems' names.

        summary() calls them System A and System B, the order of the two
        arguments. audit passes the client's own names when those letters
        would contradict them.
        """
        conf = _level(self.confidence)
        pairing = "paired" if self.paired else "independent"

        if self.method == "wilcoxon" and self.n == 0:
            return (
                f"Every item tied, so the signed-rank test and its interval "
                f"have nothing to rank ({pairing}, n=0). The data say nothing "
                f"about which system is better."
            )
        if not self.has_interval:
            return self._no_interval(pairing)

        shown = _pct if self.binary else _num
        low, high = shown(self.ci_low), shown(self.ci_high)
        head = (
            f"{self._estimate()} {shown(self.difference)} ({conf} CI: {low} "
            f"to {high}, {pairing}, {self._count()})."
        )
        if low == high:
            # Bounds a few ulps apart print the same. Saying the width, as
            # ScoreCI always does, keeps that from reading as an interval
            # of no width or as a difference known exactly.
            head += f" The interval spans {_span(self.width, self.binary)}."
        # The tail sentence follows the interval it is about.
        head += _thin_tails(self.n_boot, self.confidence)

        if self.crosses_zero:
            verdict = (
                " The interval includes zero, so the data cannot show that "
                "either system is better. That does not mean the two are "
                "level."
            )
        else:
            # The interval sits wholly on one side of zero, and that side
            # names the system. Two resamples once put the interval at 0.001
            # to 0.006 beside a mean difference of -0.001.
            higher = first if self.ci_low > 0 else second
            verdict = f" {higher} is higher by this measure."

        if self.n_discordant == 0:
            # An empty discordant table. The p-value is a convention here,
            # not a result, and the summary has to say so.
            verdict = (
                " No items changed between systems. The test has an empty "
                "table, so the p-value cannot support any claim in either "
                "direction."
            )
        elif self.n_discordant is not None:
            verdict += (
                f" {self.n_discordant} of {self.n} {_plural('item', self.n)} "
                f"changed between systems."
            )

        return head + verdict + self._disagreement()

    def _estimate(self) -> str:
        """The name of the number the head of the summary gives.

        The signed-rank method reports the Hodges-Lehmann shift, a median of
        pairwise averages, which can sit far from the mean difference. Every
        other method reports the difference of means or of pass rates.
        """
        if self.method == "wilcoxon":
            return "Hodges-Lehmann shift"
        return "Difference"

    def _count(self) -> str:
        """n as the head of the summary gives it.

        The signed-rank method sets aside the items the two systems tie on,
        so its n counts only the items that differ, and the head says so.
        """
        if self.method != "wilcoxon":
            return f"n={self.n}"
        verb = "differs" if self.n == 1 else "differ"
        return f"n={self.n} {_plural('item', self.n)} that {verb}"

    def _disagreement(self) -> str:
        """The sentence for an interval and a test that part about zero.

        The rule is _parts_about_zero, which audit's borderline finding
        uses too. Each method's interval and test are two procedures, and
        they can part near zero. McNemar's p-value is more conservative than
        Tango's interval. On a rating scale the signed-rank test can reject
        while the Hodges-Lehmann interval keeps zero as an end point.

        The score interval and the pooled z test agree about zero, since one
        is the other inverted. When an interval and its own test agree and
        the exact test on the same 0/1 scores does not back them, the
        sentence names that test and its p-value.
        """
        if not _parts_about_zero(self):
            return ""
        exact = _parting_exact_test(self)
        if exact is not None:
            return (
                f" The {self.method} interval is a large-sample method."
                + self._parting(exact, self.exact_p_value)
            )
        test = _TEST_NAMES.get(self.method, f"The {self.method} test")
        return self._parting(test, self.p_value)

    def _parting(self, test: str, p_value: float) -> str:
        """``test`` and its ``p_value`` set beside an interval it parts from."""
        if not np.isfinite(p_value):
            return (
                f" {test} gave no p-value, so nothing backs the interval about "
                f"zero. Read the direction as borderline until more items "
                f"settle it."
            )
        # They part, so a test beside an interval that keeps zero rejects.
        outcome = "rejects" if self.crosses_zero else "does not reject"
        return (
            f" {test} gives {_p_value(p_value, self.confidence)}, which "
            f"{outcome} a difference of zero at the "
            f"{_level(_complement(self.confidence))} level. The test and the "
            f"interval disagree about zero, so read the direction as "
            f"borderline until more items settle it."
        )

    def _no_interval(self, pairing: str) -> str:
        """A bound is NaN or infinite. The compare functions refuse those,
        so this is for results built some other way. Printing nan would
        read as a number, and nan fails every test against zero."""
        if not np.isfinite(self.difference):
            head = (
                f"No difference could be computed ({pairing}, "
                f"{self._count()})."
            )
        else:
            shown = (
                _pct(self.difference) if self.binary
                else _num(self.difference)
            )
            head = (
                f"{self._estimate()} {shown} with no interval ({pairing}, "
                f"{self._count()})."
            )
        return head + (
            " A bound could not be computed, so the data cannot show that "
            "either system is better."
        )

    def __str__(self) -> str:  # pragma: no cover
        return self.summary()


@dataclass(frozen=True, eq=False)
class KappaResult(_Result):
    """Cohen's or Fleiss' kappa, with an item bootstrap interval.

    Here because people ask for kappa by name. Krippendorff's alpha handles
    everything these two do and several things they do not, so
    ``rater_agreement`` is the one to reach for.

    ``n_raters`` is how many distinct raters appear. ``n_ratings_per_item``
    is how many ratings each item carries, which is the count Fleiss' kappa
    uses. The two differ when different raters graded different items. For
    Cohen's kappa both are 2. ``n_dropped`` counts items Cohen's kappa left
    out for a missing rating.

    ``ci_low`` and ``ci_high`` are a percentile bootstrap over items, NaN
    when there is no interval. ``resampled`` is False when no resample was
    drawn, either because the result was built by hand or because the items
    carried fewer than two distinct rating patterns, so every resample
    would be the same data. An item's pattern is the ratings it got.
    ``n_boot_usable`` counts the resamples that had a kappa. A resample
    with every rating in one category has none, and past 10% of those the
    interval is refused. The interval runs narrow below about 40 items, and
    the kappa functions give the measured figures. When ``n_boot`` is below
    2 / (1 - ``confidence``), 40 at 95%, the summary says each tail holds
    fewer than one resample.

    On perfect agreement every defined resample gives kappa 1.000, so the
    interval is 1.000 to 1.000. The numbers stay as they are, and the
    summary says the interval has no width and does not measure sampling
    error, as the summary on alpha does.

    Fields after ``method`` were added in 0.7.0 with defaults, so a result
    built the old way still works and reads as having no interval.
    """

    kappa: float
    p_observed: float
    p_expected: float
    n_items: int
    n_raters: int
    n_categories: int
    method: str
    ci_low: float = float("nan")
    ci_high: float = float("nan")
    confidence: float = 0.95
    n_boot: int = 0
    n_boot_usable: int = 0
    resampled: bool = False
    n_dropped: int = 0
    n_ratings_per_item: int = 0

    @property
    def has_interval(self) -> bool:
        return self.ci_low == self.ci_low and self.ci_high == self.ci_high

    def summary(self) -> str:
        name = "Cohen's" if self.method == "cohen" else "Fleiss'"
        if not (self.kappa == self.kappa):  # NaN
            return (
                f"{name} kappa is undefined. Every rating fell in one "
                f"category, so agreement by chance is already total and "
                f"there is nothing left for kappa to measure."
                + self._dropped_sentence()
            )

        if self.method == "fleiss" and self.n_ratings_per_item:
            who = (
                f"{self.n_ratings_per_item} ratings per item from "
                f"{self.n_raters} {_plural('rater', self.n_raters)}"
            )
        else:
            who = f"{self.n_raters} raters"
        design = (
            f"{self.n_items} {_plural('item', self.n_items)}, {who}, "
            f"{self.n_categories} categories"
        )
        if self.has_interval:
            conf = _level(self.confidence)
            opening = (
                f"{name} kappa {_agree(self.kappa)} ({conf} CI: "
                f"{_agree(self.ci_low)} to {_agree(self.ci_high)}, {design})."
            )
        else:
            opening = f"{name} kappa {_agree(self.kappa)} ({design})."
        head = (
            f"{opening} "
            f"Raters agreed on {_pct(self.p_observed)} of ratings, "
            f"and {_pct(self.p_expected)} was expected by chance."
            + self._dropped_sentence()
            + self._no_interval_sentence()
            + _no_width(
                self.kappa, self.ci_low, self.ci_high, self.n_boot,
                self.n_boot_usable,
                f"{self.n_items} {_plural('item', self.n_items)}",
                statistic="kappa",
            )
            + (_thin_tails(self.n_boot, self.confidence)
               if self.has_interval else "")
        )
        tail = (
            " Kappa moves with how often each category is used, so the same "
            "raters score lower on a lopsided scale than a balanced one. "
            "Krippendorff's alpha moves the same way, because it also "
            "corrects for chance using how often each category is used. "
            "Prefer rater_agreement for anything you report, since alpha "
            "handles missing ratings, more than two raters and ordered scales."
        )
        return head + tail

    def _dropped_sentence(self) -> str:
        if not self.n_dropped:
            return ""
        were = "was" if self.n_dropped == 1 else "were"
        return (
            f" {self.n_dropped} {_plural('item', self.n_dropped)} with a "
            f"missing rating {were} left out."
        )

    def _no_interval_sentence(self) -> str:
        """Why there is no interval, when there is still a kappa."""
        if self.has_interval:
            return ""
        if self.n_boot == 0:
            return " No interval was computed."
        if not self.resampled:
            if self.n_items == 1:
                return (
                    " There is no interval. One item resampled is the same "
                    "item every time, so there is no spread to measure."
                )
            return (
                " There is no interval. Every item carries the same ratings, "
                "so every resample is the same data and there is no spread to "
                "measure."
            )
        dropped = self.n_boot - self.n_boot_usable
        those = (
            "That resample is the one" if dropped == 1
            else "Those resamples are the ones"
        )
        return (
            f" There is no interval, because {dropped} of {self.n_boot} "
            f"{_plural('resample', self.n_boot)} came back undefined. That is "
            f"more than the {(1 - _MIN_USABLE_SHARE) * 100:.0f}% this reports "
            f"through. {those} where every rating fell in one category, so "
            f"percentiles of the rest would understate the upper bound."
        )

    def __str__(self) -> str:  # pragma: no cover
        return self.summary()


# Below this share of usable bootstrap resamples the interval is refused
# rather than computed from the survivors. Undefined resamples are the
# unanimous ones, so dropping them shaves the top off the distribution and
# pulls the upper bound down, hardest exactly when agreement is high.
_MIN_USABLE_SHARE = 0.90

# Krippendorff's conventional decision lines for drawing conclusions from
# coded data. By that convention, above 0.800 is treated as reliable, 0.667
# to 0.800 supports tentative conclusions, and below 0.667 supports none.
_ALPHA_RELIABLE = 0.800
_ALPHA_FLOOR = 0.667


def _band_verdict(low, high, has_interval, subject, below):
    """Where the interval on alpha sits against Krippendorff's two lines.

    The lines at 0.667 and 0.800 are conventions for drawing conclusions
    from coded data, which Krippendorff proposed. They are not universal
    laws. A study can justify a stricter or looser line. The sentences call
    them conventional for that reason.

    The interval decides, the way it does everywhere else in the package. A
    band is named only when the whole interval sits inside it. An interval
    that runs over a line has not shown which side of it the value falls.
    ``subject`` names what is being measured, and ``below`` is the sentence
    for an interval wholly under the floor.
    """
    floor, bar = f"{_ALPHA_FLOOR:.3f}", f"{_ALPHA_RELIABLE:.3f}"
    if not has_interval:
        return (
            f" Without an interval there is nothing to place {subject} "
            f"against the conventional lines at {floor} and {bar}, so the "
            f"data cannot show that it clears either. That does not mean it "
            f"falls short of them."
        )
    if low > _ALPHA_RELIABLE:
        return (
            f" The whole interval sits above {bar}, the conventional bar for "
            f"treating coded data as reliable."
        )
    if high < _ALPHA_FLOOR:
        return (
            f" The whole interval sits below {floor}, the conventional floor "
            f"for drawing any conclusion from coded data." + below
        )
    if low > _ALPHA_FLOOR and high < _ALPHA_RELIABLE:
        return (
            f" The whole interval sits between {floor} and {bar}, which "
            f"supports tentative conclusions and no firm ones."
        )
    if low > _ALPHA_FLOOR:
        return (
            f" The interval clears {floor}, which supports tentative "
            f"conclusions. It runs both sides of {bar}, so the data cannot "
            f"show that {subject} reaches the bar for reliable coded data. "
            f"That does not mean it falls short of it."
        )
    return (
        f" The interval runs both sides of {floor}, the conventional floor "
        f"for drawing any conclusion from coded data, so the data cannot "
        f"show that {subject} clears it. That does not mean it falls short "
        f"of it."
    )


def _no_width(value, low, high, n_boot, n_usable, items,
              statistic: str = "alpha") -> str:
    """The sentences for an interval on alpha or kappa with no width.

    Empty when the interval has width or there is none. Perfect agreement
    is the usual way here. Every resample of items that all match has no
    observed disagreement, so each one that is defined gives 1.000 and the
    percentiles collapse onto it. That interval reflects the data having no
    disagreement in it. It is no measure of sampling error, and a perfect
    record on a few items still fits a population where raters sometimes
    differ. ``items`` names the items the record is on, such as "12 items
    graded more than once". ``statistic`` names the figure, "alpha" or
    "kappa".
    """
    if not low == high:  # False for NaN too
        return ""
    if value == 1.0 and low == 1.0:
        every = (
            "Every resample" if n_usable >= n_boot else
            f"Every one of the {n_usable} resamples that came back defined, "
            f"out of {n_boot},"
        )
        return (
            f" {every} gave {statistic} 1.000, so the interval has no width "
            f"and does not measure sampling error. A perfect record on "
            f"{items} is still consistent with some disagreement on items "
            f"like these."
        )
    return (
        f" The interval has no width, because the resamples at both of its "
        f"ends gave {statistic} {_agree(low)}. An interval with no width does "
        f"not measure sampling error."
    )


def _no_width_verdict(value, low, high, n_boot, n_usable, items, band) -> str:
    """The band sentence, with an interval that has no width disclosed first.

    At perfect agreement the band sentence would read 1.000 to 1.000 as the
    whole interval sitting above the bar, so it is replaced by one that
    places the point estimate and says what the interval cannot show.
    Below 1.000 the band sentence follows the disclosure unchanged.
    """
    disclosure = _no_width(value, low, high, n_boot, n_usable, items)
    if not disclosure:
        return band
    if value == 1.0 and low == 1.0:
        return disclosure + (
            f" The point estimate sits above {_ALPHA_RELIABLE:.3f}, the "
            f"conventional bar for treating coded data as reliable. This "
            f"interval cannot show how far below 1.000 agreement could fall "
            f"on more items."
        )
    return disclosure + band


def _fixed_verdict(value, subject, below, band, opening="") -> str:
    """The band sentence for an alpha that no resample can move.

    When every item carries the same ratings, every resample of the items is
    the same data, so no interval is drawn and alpha cannot move. A value
    that cannot move and sits below a line sits below it, the way an
    interval wholly below the line does, so the sentence never says it may
    not fall short. At or above a line the value still measures no sampling
    error, so it cannot show that it clears the line. From the bar up
    ``band`` is returned unchanged. ``opening`` says why no resample can
    move the value, for a summary that has not said so already.
    """
    floor, bar = f"{_ALPHA_FLOOR:.3f}", f"{_ALPHA_RELIABLE:.3f}"
    if value < _ALPHA_FLOOR:
        return (
            f"{opening} The alpha itself sits below {floor}, the conventional "
            f"floor for drawing any conclusion from coded data." + below
        )
    if value < _ALPHA_RELIABLE:
        return (
            f"{opening} The alpha itself sits below {bar}, the conventional "
            f"bar for treating coded data as reliable. With no spread to "
            f"measure, the data cannot show that {subject} clears {floor}."
        )
    return band


# How many leave-one-out alphas the agreement summary lists. The full table
# is in rater_dropout.
_DROPOUT_LISTED = 5

# A leave-one-out alpha within this many ulps of alpha prints as no change.
# Alpha is computed as 1 - (n - 1) D_o / D_e. Take M as the larger of 1 and
# the sizes of the two alphas. The ratio is then at most 2M in size, and the
# product, the quotient and the subtraction from 1 each round by at most half
# an ulp of 2M, which is one ulp of M. So each alpha lands within 3 ulps of M
# of what its two sums give, and two alphas whose sums agree land within 6.
# Eight leaves a little room for rounding inside the sums. In 468 built
# datasets where dropping a rater leaves alpha unchanged in exact arithmetic,
# the largest gap was 2.5 ulps of 1. The rule follows the one scores uses
# for rounding read as no spread. Rounding inside the sums of a very large
# table can go past it, and such a shift prints as the figure it is.
_DROPOUT_ROUNDING_ULPS = 8


def _no_change(alpha: float, without: float, delta: float) -> bool:
    """True when a leave-one-out shift is floating-point rounding.

    ``delta`` is the shift as the table holds it, ``without`` minus
    ``alpha``. See ``_DROPOUT_ROUNDING_ULPS`` for the rule.
    """
    largest = max(1.0, abs(float(alpha)), abs(float(without)))
    return bool(abs(float(delta)) <= _DROPOUT_ROUNDING_ULPS * np.spacing(largest))


@dataclass(frozen=True, eq=False)
class AgreementResult(_Result):
    """Krippendorff's alpha, plus the two tables that say where it came from.

    ``item_disagreement`` ranks items by how much the graders differed on
    them, normalised so an item graded ten times is not punished against one
    graded twice. Items that disagree by the same amount keep the order they
    first appear in. That holds exactly for labels, for ranks and for whole
    or half grades. A decimal such as 0.1 has no exact binary form, so two
    items that should tie on decimal grades can differ in the last digit.
    ``rater_dropout`` recomputes alpha with each rater removed.

    Both tables invite a reader to act on the top row. ``summary()`` lists
    the leave-one-out alphas and names no rater, because the package has no
    test of whether a shift is larger than noise. The rule it used to apply,
    and why it was withdrawn, is in ``dropout_is_distinguishable``.

    ``alpha`` is NaN when the data cannot carry an estimate. That happens
    when fewer than two items were graded twice, or when every rating that
    could be compared was the same value. Neither is perfect agreement and
    neither gets a number. The second case is an exact count of distinct
    values, so constant decimals such as 0.1 are undefined too.

    ``summary()`` places the interval against 0.667 and 0.800. These are
    Krippendorff's conventional decision lines for drawing conclusions from
    coded data. They are not universal laws. Above 0.800 is the usual bar for
    reliable data, and 0.667 to 0.800 the usual range for tentative
    conclusions. A study with higher stakes can justify a stricter line.
    Several things move the line a study needs, or how far an alpha can be
    read against it. They are what a wrong grade costs downstream, how many
    items were graded twice, which raters graded which items, how many
    ratings are missing, and how often each category is used, since a rare
    category pulls alpha down at the same raw agreement. The width of the
    interval matters too, and so does the chance correction, since kappa and
    alpha differ slightly on the same data. An undefined alpha sits on
    neither side of either line.

    The dataclass is frozen at the top level only. ``item_disagreement``
    and ``rater_dropout`` are ordinary DataFrames, built fresh for each
    call and shared with nothing else, so editing one changes that result
    and nothing more. Copy them before editing if the original matters.
    ``==`` compares the frames cell by cell, and the hash leaves them out.

    ``identical_items`` is True when two or more items were graded more
    than once and all of them carry the same ratings, whichever rater gave
    which. Every resample of those items is the same data, so no interval
    is drawn and ``ci_low`` and ``ci_high`` are NaN. No resample can move
    alpha then, so ``summary()`` reads alpha itself against the lines. Below
    a line it says alpha sits below it. Such items give a negative alpha
    whenever it is defined, so from ``rater_agreement`` the summary says
    alpha sits below 0.667. The field was added in 0.7.0
    with a default of False, so a result built by hand reads as before.

    ``n_shared_labels`` counts the distinct labels that two or more raters
    used on the items graded more than once, compared the way alpha compares
    them. At the nominal level a count of 0 means no item could get two
    matching ratings. With text labels that is almost always one grade
    written two ways, such as '1' and '01', and the summary says so before
    any advice about the rubric. ``text_labels`` is True when any rating is
    a string. With numbers there is no second spelling, since 1 and 1.0 are
    one label, so the summary says the raters used different parts of the
    scale and gives the usual advice about the rubric. Both fields were
    added in 0.7.0 with a default of None, which a result built by hand
    keeps. None for ``n_shared_labels`` says nothing, and None for
    ``text_labels`` reads as text.

    When ``n_boot`` is below 2 / (1 - ``confidence``), 40 at 95%, the
    summary says each tail of the interval holds fewer than one resample.

    A leave-one-out alpha within a few ulps of alpha prints as no change.
    The rule is in ``_DROPOUT_ROUNDING_ULPS``. The table keeps every figure
    as computed.
    """

    alpha: float
    ci_low: float
    ci_high: float
    n_items: int
    n_raters: int
    n_overlapping_items: int
    level: str
    item_disagreement: pd.DataFrame
    rater_dropout: pd.DataFrame
    confidence: float = 0.95
    n_boot: int = 0
    n_boot_usable: int = 0
    identical_items: bool = False
    n_shared_labels: Optional[int] = None
    text_labels: Optional[bool] = None

    @property
    def has_interval(self) -> bool:
        return self.ci_low == self.ci_low and self.ci_high == self.ci_high

    @property
    def width(self) -> float:
        return self.ci_high - self.ci_low

    @property
    def dropout_is_distinguishable(self) -> bool:
        """The withdrawn naming rule, kept so existing callers still work.

        Withdrawn from the summary and the audit in 0.4.0. Nothing in the
        package reads it now.

        The rule compares the largest leave-one-out shift with half the width
        of the interval on alpha. That is the sampling error on alpha, and
        the shift has a sampling error of its own that can be much larger.
        In 500 simulated evals with three raters who differ only by chance,
        each wrong 10% of the time on 60 items, it fired in 4.2% when every
        rater graded every item. When the third rater graded a fifth of the
        items it fired in 32.0%, and every time the rater at the top of the
        table was one of the two who graded everything. Dropping one of them
        leaves the other two overlapping on few items, so the leave-one-out
        alpha is noisy and the shift clears the bar by chance. It fired on a
        rater wrong three times as often as the other two in 72.4%.

        An interval on the shift itself is what the rule needs, and the
        package does not compute one. Without an interval on alpha the rule
        answers False.
        """
        if not self.has_interval or self.rater_dropout.empty:
            return False
        best = self.rater_dropout["delta"].max()
        return bool(best == best and best > self.width / 2)

    @property
    def top_dropout_rater(self) -> Optional[str]:
        """Always None since 0.4.0.

        It named the first row of the dropout table when
        ``dropout_is_distinguishable`` held, and that rule named raters on
        noise. It stays so existing callers keep working. Read
        ``rater_dropout`` for the leave-one-out figures.
        """
        return None

    def summary(self) -> str:
        if self.n_overlapping_items == 0:
            return (
                "Agreement was never measurable. No item was graded by more "
                "than one rater, so there is nothing to compare and "
                "Krippendorff's alpha does not exist for this data. Grade a "
                "sample of items twice and run this again."
            )

        carried = (
            f"{self.n_overlapping_items} of {self.n_items} "
            f"{_plural('item', self.n_items)} graded more than once"
        )

        if self.alpha != self.alpha:  # NaN
            return self._undefined(carried) + self._dropout_sentence()

        # The band sentence reads the bounds against these two lines.
        lines = (_ALPHA_FLOOR, _ALPHA_RELIABLE)
        if self.has_interval:
            head = (
                f"Krippendorff's alpha {_agree(self.alpha)} "
                f"({_level(self.confidence)} CI: {_agree(self.ci_low, lines)} "
                f"to {_agree(self.ci_high, lines)}, {self.level}, {carried})."
                + _thin_tails(self.n_boot, self.confidence)
            )
        else:
            head = (
                f"Krippendorff's alpha {_agree(self.alpha)} "
                f"({self.level}, {carried})." + self._refusal_sentence()
            )

        return (
            head + self._no_shared_label_sentence() + self._verdict()
            + self._dropout_sentence()
        )

    @property
    def _no_shared_labels(self) -> bool:
        """No two raters used a label in common, at the nominal level.

        Ordinal and interval read labels as numbers, so '1' and '01' are one
        label there, and two raters on disjoint numbers can be a real
        difference in how they use the scale.
        """
        return self.level == "nominal" and self.n_shared_labels == 0

    def _no_shared_label_sentence(self) -> str:
        if not self._no_shared_labels:
            return ""
        opening = (
            " No two raters used a label in common, so no item could get two "
            "matching ratings."
        )
        if self.text_labels is False:
            # 1 and 1.0 are one label, so numbers have no second spelling.
            return opening + (
                " The labels are numbers, so the raters used different parts "
                "of the scale, such as 1 and 2 against 4 and 5. If the scale "
                "is ordered, level='ordinal' reads how far apart they were."
            )
        return opening + (
            " That usually means the raters wrote the same grade in different "
            "ways, such as '1' and '01'."
        )

    @property
    def _no_variance(self) -> bool:
        """Every pairable rating was the same value.

        vs_chance divides by expected disagreement, so it is NaN across the
        board exactly when there was none.
        """
        table = self.item_disagreement
        return bool(not table.empty and table["vs_chance"].isna().all())

    def _undefined(self, carried: str) -> str:
        """Why there is no alpha. Two causes, and they are opposite news.

        Checked in the same order as the dropout notes, with agreement
        first, because a rubric everyone applied identically is a finding and
        a thin overlap is a scheduling problem.
        """
        if self._no_variance:
            return (
                f"Krippendorff's alpha is undefined ({self.level}, "
                f"{carried}). Every rating that could be compared was "
                f"identical, so there is no disagreement to divide by. This "
                f"comes from a scale nobody varied. It is not perfect "
                f"agreement."
            )
        return (
            f"Krippendorff's alpha is undefined ({self.level}, {carried}). "
            f"One item cannot carry a reliability estimate, so there is no "
            f"number to report and no interval around it. The arithmetic "
            f"does return a value at this size, which is why it is withheld "
            f"rather than shown. Grade a larger sample twice."
        )

    def _refusal_sentence(self) -> str:
        """Why there is no interval, when there is still an alpha."""
        if self.n_boot == 0:
            return " An interval was not requested."
        if self.identical_items:
            return (
                " There is no interval. Every item graded more than once "
                "carries the same ratings, so every resample is the same data "
                "and there is no spread to measure."
            )
        dropped = self.n_boot - self.n_boot_usable
        those = (
            "That resample is the unanimous one" if dropped == 1
            else "Those resamples are the unanimous ones"
        )
        return (
            f" There is no interval. {dropped} of {self.n_boot} "
            f"{_plural('resample', self.n_boot)} came back undefined, above "
            f"the {(1 - _MIN_USABLE_SHARE) * 100:.0f}% this reports through. "
            f"{those}, so percentiles of the rest would understate the upper "
            f"bound."
        )

    def _verdict(self) -> str:
        if self._no_shared_labels and self.text_labels is not False:
            below = (
                " Check how each rater wrote the labels before changing the "
                "rubric or reading anything into the scores it produced."
            )
        else:
            below = (
                " Fix the rubric before reading anything into the scores it "
                "produced."
            )
        band = _band_verdict(
            self.ci_low,
            self.ci_high,
            self.has_interval,
            "rater agreement",
            below,
        )
        if self.identical_items and not self.has_interval:
            # With the interval switched off the head has not said why no
            # resample can move alpha, so the verdict says it.
            opening = "" if self.n_boot else (
                " Every item graded more than once carries the same ratings, "
                "so every resample would be the same data."
            )
            band = _fixed_verdict(
                self.alpha, "rater agreement", below, band, opening,
            )
        return _no_width_verdict(
            self.alpha, self.ci_low, self.ci_high, self.n_boot,
            self.n_boot_usable, self._record, band,
        )

    @property
    def _record(self) -> str:
        """The items alpha was measured on, as the summary names them."""
        n = self.n_overlapping_items
        return f"{n} {_plural('item', n)} graded more than once"

    def _dropout_sentence(self) -> str:
        """The leave-one-out alphas in words, with no verdict on them.

        The package has no test of whether a shift is larger than noise, so
        this lists the figures and names nobody. ``dropout_is_distinguishable``
        holds the rule that used to name a rater here.
        """
        table = self.rater_dropout
        if table.empty:
            return ""

        if table["alpha_without"].isna().all():
            if len(table) == 2:
                # Two raters. Dropping either leaves one, so this is the
                # design and says nothing about the raters.
                return (
                    " Leaving one rater out needs at least three raters, "
                    "since dropping one of two leaves nobody to compare."
                )
            return (
                " Every leave-one-out alpha is undefined, so the data cannot "
                "show that any one rater is pulling alpha down."
            )

        shown = table.head(_DROPOUT_LISTED)
        parts = []
        for row in shown.itertuples(index=False):
            if row.alpha_without != row.alpha_without:
                parts.append(f"undefined without {row.rater_id}")
            elif _no_change(self.alpha, row.alpha_without, row.delta):
                parts.append(
                    f"{_agree(self.alpha)} without {row.rater_id} (no change)"
                )
            else:
                parts.append(
                    f"{_agree(row.alpha_without)} without {row.rater_id} "
                    f"({_signed(row.delta)})"
                )
        rest = len(table) - len(shown)
        more = f", with {rest} more in rater_dropout" if rest else ""
        return (
            f" Leaving one rater out at a time gives alpha of {_join(parts)}"
            f"{more}. The package does not judge whether any of these shifts "
            f"is larger than noise, so it names no rater. A rater near the "
            f"top of this list is a lead to check rather than a finding."
        )

    def __str__(self) -> str:  # pragma: no cover
        return self.summary()


# --------------------------------------------------------------------------
# pairwise
# --------------------------------------------------------------------------

# How the two tie policies read in a summary. Davidson's model is the third
# entry a reader might expect and it is deliberately absent. See
# evalaudit.pairwise for why there is a hook and no implementation.
_TIE_WORDS = {
    "split": "ties split",
    "drop": "ties dropped",
}


def _join(names) -> str:
    """Names in a sentence, with the Oxford comma."""
    names = list(names)
    if len(names) == 1:
        return str(names[0])
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return ", ".join(str(n) for n in names[:-1]) + f", and {names[-1]}"


@dataclass(frozen=True, eq=False)
class BTResult(_Result):
    """Bradley-Terry ratings, and how few of the models they actually order.

    ``ratings`` carries one row per model with its rating, an interval and
    the number of comparisons behind it. ``win_matrix`` is the modelled
    probability that the row model beats the column model. ``pairs`` has one
    row per pair of models, higher-rated model first, with the gap between
    their ratings, a percentile interval on that gap, and whether the pair
    is separable. ``separable_pairs`` is the separable rows of ``pairs``.

    A pair is separable when the interval on its gap excludes zero.
    ``n_separable`` against ``n_pairs`` is the number worth reporting. A
    six-model leaderboard has fifteen pairs, and published boards routinely
    rank all six off data that orders a few of them.

    Each gap interval is pointwise. It is built to cover its own pair at the
    stated confidence, with no adjustment for the number of pairs, so the
    chance that every pair's interval covers at once is no higher than that.
    ``n_separable`` counts pairs whose own interval excludes zero. It is not
    a family-wise claim about all of them together, and ``summary()`` says
    so beside the count whenever a pair separates and there is more than
    one pair. In simulation with six models and fifteen pairs, all six
    equally strong, at least one pair came out separable in 38% to 43% of
    benchmarks. That design resampled items with 500 resamples per fit, at
    150, 600 and 3,000 comparisons, with balanced and unbalanced counts per
    pair and with prompts that shift model strength, over 500 to 1,000
    benchmarks per setting. ``examples/simultaneous_coverage_study.py``
    reproduces it.

    A pair that does not separate is one the data has not established an
    order for, in either direction. The data does not show those two models
    level. More comparisons could separate them, and nothing here says how
    many it would take.

    The ratings are differences and nothing else. One model is pinned at zero
    to make the fit identifiable, and which one is a free choice, so the level
    of a single rating carries no information. Only gaps do. The rating
    intervals are on each rating measured against the average of the field,
    then shifted onto the anchor named in ``reference``. Anchoring them on
    the reference instead would hand the reference an interval of width
    zero. The gap intervals need no anchor. A constant added to both ratings
    cancels in the gap, so no choice of reference moves them or changes
    ``n_separable``.

    Before 0.3.0 a pair was called separable when its two rating intervals
    did not overlap. That test undercounts. Two rating intervals can overlap
    while the gap between them is well measured, because both ratings carry
    the error of the field average they are measured against, and that error
    cancels in the gap.

    ``resample`` records what one bootstrap draw picked up, ``"items"`` or
    ``"comparisons"``. ``n_missing_item_ids`` counts the comparisons that
    carry no item id, and ``n_items`` counts only the ids that are there.

    ``rating`` is NaN for every model when the fit does not exist. That is
    two situations and they are not the same. ``connected`` is False when the
    models fall into groups that never met, so there is no common scale.
    ``undefeated`` or ``winless`` is non-empty when they all met and some set
    of models never lost outside itself, which sends its rating to infinity.
    ``undefeated`` lists every model in any such set. ``undefeated_groups``
    keeps the sets apart, since two models that each swept the field and
    never met are two sets. ``winless`` and ``winless_groups`` are the same
    for sets that never won.

    ``rating`` is also NaN for every model when a maximum exists and the
    solver did not reach it. Then ``converged`` is False. A resample whose
    fit did not converge is dropped like an undefined one, and
    ``n_boot_unconverged`` counts them. ``n_missing_winners`` counts the
    rows with no winner, which were read as ties.

    ``n_resampled`` is how many items the bootstrap drew from, or how many
    comparisons when ``resample`` is ``"comparisons"``. It is the sample size
    behind the intervals, and ``summary()`` gives it. ``n_decisive`` is how
    many of those carry a decisive result, where some model won more than it
    lost. ``n_decisive_needed`` is the fewest an interval needs, 5 at 90%, 6
    at 95% and 8 at 99%, the rule ``compare_paired`` has for items that
    differ. With fewer, the ratings are here, every bound is NaN, no pair is
    separable and ``summary()`` gives the counts. All three are None when no
    interval was asked for or there is no fit.

    When ``n_boot`` is below 2 / (1 - ``confidence``), 40 at 95%, the
    summary says each tail of the intervals holds fewer than one resample.

    The dataclass is frozen, which stops the fields being reassigned. The
    frames inside are ordinary pandas frames and can still be edited in
    place. No frame shares memory with the input or with another result,
    so an edit changes only the frame it is made on. Copy a frame before
    editing it if the result is still in use. ``==`` compares the frames
    cell by cell, and the hash leaves them out.
    """

    ratings: pd.DataFrame
    win_matrix: pd.DataFrame
    separable_pairs: pd.DataFrame
    reference: str
    ties: str
    n_models: int
    n_comparisons: int
    n_ties: int
    n_dropped: int
    n_items: int
    n_pairs: int
    connected: bool
    comparable_groups: tuple
    undefeated: tuple
    winless: tuple
    confidence: float = 0.95
    n_boot: int = 0
    n_boot_usable: int = 0
    elo_scale: Optional[float] = None
    elo_base: Optional[float] = None
    resample: str = "items"
    pairs: Optional[pd.DataFrame] = None
    n_missing_item_ids: int = 0
    converged: bool = True
    n_boot_unconverged: int = 0
    n_missing_winners: int = 0
    undefeated_groups: tuple = ()
    winless_groups: tuple = ()
    n_resampled: Optional[int] = None
    n_decisive: Optional[int] = None
    n_decisive_needed: Optional[int] = None

    @property
    def has_fit(self) -> bool:
        """True when the maximum exists, is unique, and the fit reached it.

        Ford's condition. Every model has to be reachable from every other
        through a chain of wins, which is stronger than everyone having
        played. A model that never lost has no finite rating. A fit that
        stopped before it converged has no ratings either.
        """
        return self.connected and not self.undefeated and self.converged

    @property
    def has_interval(self) -> bool:
        if self.ratings.empty:
            return False
        return bool(self.ratings["ci_low"].notna().all())

    @property
    def is_elo(self) -> bool:
        return self.elo_scale is not None

    @property
    def n_separable(self) -> int:
        return int(len(self.separable_pairs))

    @property
    def units(self) -> str:
        return "Elo" if self.is_elo else "log-odds"

    def summary(self) -> str:
        if not self.connected:
            return self._disconnected()
        if self.undefeated:
            return self._no_maximum()
        if not self.converged:
            return self._not_converged()
        return (
            self._head()
            + self._blank_winner_sentence()
            + self._separability()
            + (_thin_tails(self.n_boot, self.confidence)
               if self.has_interval else "")
            + self._unconverged_sentence()
            + self._resample_sentence()
            + self._reference_sentence()
        )

    # -- the two refusals ---------------------------------------------------

    def _disconnected(self) -> str:
        groups = "; ".join(_join(g) for g in self.comparable_groups)
        return (
            f"No ratings. The {self.n_models} models fall into "
            f"{len(self.comparable_groups)} groups that never met: {groups}. "
            f"Bradley-Terry puts models on one scale by chaining comparisons "
            f"between them, and there is no chain from one group to the "
            f"next, so nothing here can rank them against each other. Run "
            f"comparisons across the groups, or rate each group on its own "
            f"and report them as separate boards."
        )

    def _no_maximum(self) -> str:
        head = (
            f"No ratings. Every model was compared, and the fit still does "
            f"not exist. "
        )
        unbeaten = self._sets(self.undefeated_groups, self.undefeated)
        winless = self._sets(self.winless_groups, self.winless)
        if len(self.undefeated) == 1:
            body = (
                f"{self.undefeated[0]} never lost a comparison, so the "
                f"likelihood keeps rising as its rating goes up and there is "
                f"no maximum to report."
            )
        elif len(unbeaten) > 1:
            body = self._several_sets(unbeaten, "lost", "up")
        elif len(self.winless) == 1:
            body = (
                f"{self.winless[0]} never won a comparison, so the "
                f"likelihood keeps rising as its rating goes down and there "
                f"is no maximum to report."
            )
        elif len(winless) > 1:
            body = self._several_sets(winless, "won", "down")
        else:
            body = (
                f"No model outside {_join(self.undefeated)} ever beat a "
                f"model inside it, so that group's ratings run away from the "
                f"rest and there is no maximum to report."
            )
        return head + body + (
            " A rating needs every model reachable from every other through "
            "a chain of wins, which a clean sweep breaks. Report the record "
            "directly, or add comparisons that close the chain."
        )

    @staticmethod
    def _sets(groups, members) -> tuple:
        """The separated sets as groups.

        A result built before the groups were recorded has only the flat
        list, and that list is then read as one set.
        """
        if groups:
            return tuple(groups)
        return (tuple(members),) if members else ()

    @staticmethod
    def _several_sets(groups, verb: str, direction: str) -> str:
        """The sentence for more than one unbeaten, or winless, set."""
        if all(len(g) == 1 for g in groups):
            return (
                f"{_join(g[0] for g in groups)} each never {verb} a "
                f"comparison, so the likelihood keeps rising as their "
                f"ratings go {direction} and there is no maximum to report."
            )
        against = "lost to" if verb == "lost" else "beat"
        named = "; ".join(_join(g) for g in groups)
        return (
            f"{len(groups)} separate groups never {against} a model outside "
            f"themselves. They are {named}. Their ratings run away from the "
            f"rest and there is no maximum to report."
        )

    def _not_converged(self) -> str:
        return (
            "No ratings. Every model was compared and a maximum exists, but "
            "the fit did not converge, so the numbers it reached are not "
            "reported. This happens when a record is so lopsided that double "
            "precision cannot pin the ratings down. Report the record "
            "directly, or look for a model that almost never loses or almost "
            "never wins."
        )

    # -- the ordinary report ------------------------------------------------

    def _blank_winner_sentence(self) -> str:
        """Said only when some rows had no winner and were read as ties."""
        k = self.n_missing_winners
        if not k:
            return ""
        if k == 1:
            told = "1 row had no winner recorded and was counted as a tie."
            drop = "drop that row"
        else:
            told = f"{k} rows had no winner recorded and were counted as ties."
            drop = "drop those rows"
        return (
            f" {told} If a blank means the judgement was never made, {drop} "
            f"before fitting."
        )

    def _unconverged_sentence(self) -> str:
        """Said only when some resamples were set aside for not converging."""
        k = self.n_boot_unconverged
        if not k:
            return ""
        they = "It was" if k == 1 else "They were"
        return (
            f" {k} of the {self.n_boot} "
            f"{_plural('resample', self.n_boot)} did not converge. {they} "
            f"set aside and counted as undefined."
        )

    def _head(self) -> str:
        scale = (
            f"Elo ratings (scale {self.elo_scale:g}, base {self.elo_base:g})"
            if self.is_elo
            else "Bradley-Terry ratings"
        )
        ties = _TIE_WORDS.get(self.ties, self.ties)
        if self.ties == "drop" and self.n_dropped:
            ties = f"{ties}, {self.n_dropped} of them"
        elif self.n_ties:
            ties = f"{ties}, {self.n_ties} of them"
        return (
            f"{scale} for {self.n_models} models from "
            f"{self.n_comparisons} {_plural('comparison', self.n_comparisons)} "
            f"({ties})."
        )

    def _separability(self) -> str:
        if not self.has_interval:
            return self._no_interval_sentence()

        conf = _level(self.confidence)
        # The verb agrees with the separable count, as in "1 of 15 pairs
        # is". A single pair takes "is" whether it separates or not.
        verb = "is" if 1 in (self.n_separable, self.n_pairs) else "are"
        head = (
            f" {self.n_separable} of {self.n_pairs} "
            f"{_plural('pair', self.n_pairs)} {verb} separable at {conf}, "
            f"meaning the interval on the gap between the two ratings "
            f"excludes zero."
        )
        if self.n_separable == 0:
            return head + (
                " This data does not establish an order for any pair. A "
                "ranking built on it puts the models in a line this data has "
                "not established. That does not mean the models are level. "
                "More comparisons could separate them."
            )
        if self.n_pairs > 1:
            # The count is pointwise. With one pair it is also family-wise.
            head += (
                f" Each pair's interval is read on its own, so across "
                f"{self.n_pairs} pairs some separations can come from chance."
            )
        rest = self.n_pairs - self.n_separable
        if rest == 0:
            return head + " Every pair is ordered by this data."
        which = "that pair" if rest == 1 else "those pairs"
        return head + (
            f" For the other {rest} {_plural('pair', rest)} the interval "
            f"includes zero, so this data does not establish an order for "
            f"{which} in either direction. That does not mean the models are "
            f"level. More comparisons could separate them. A leaderboard that "
            f"puts those models in a line is showing an order this data has "
            f"not established."
        )

    def _resample_sentence(self) -> str:
        """What was resampled and how many there were.

        Resampling comparisons over shared items gets a warning. Sharing is
        counted among the comparisons that carry an item id. One with no id
        cannot be shown to share a prompt with anything, so with every id
        distinct, or every id missing, there is no warning.
        """
        if not self.has_interval:
            return ""
        labelled = self.n_comparisons - self.n_missing_item_ids
        if self.resample != "comparisons" or not 0 < self.n_items < labelled:
            return self._sample_size_sentence()
        if self.n_missing_item_ids:
            which = f"the {labelled} comparisons that carry an item id"
        else:
            which = f"these {self.n_comparisons} comparisons"
        return (
            f" The intervals resample single comparisons, and {which} share "
            f"{self.n_items} {_plural('item', self.n_items)}. Judgements of "
            f"the same item tend to move together, so intervals built this "
            f"way can run narrow. The default resamples whole items."
        )

    def _sample_size_sentence(self) -> str:
        n = self.n_resampled
        if n is None:
            # a result built by hand, or before the count was recorded
            return ""
        what = (
            f"{n} {_plural('comparison', n)} one at a time"
            if self.resample == "comparisons"
            else f"{n} {_plural('item', n)}"
        )
        return (
            f" The intervals resample the {what}, so {n} is the sample size "
            f"behind them."
        )

    def _no_interval_sentence(self) -> str:
        if self.n_boot == 0:
            return (
                " No interval was requested, so no pair can be called "
                "separable. Separability is the finding here, so run this "
                "again with resamples."
            )
        if (self.n_decisive or 0) < (self.n_decisive_needed or 0):
            return self._too_few_decisive_sentence()
        if self.n_boot_usable >= _MIN_USABLE_SHARE * self.n_boot:
            # Few enough came back undefined, so the interval was dropped for
            # having fewer than two usable resamples. Only n_boot=1 gets here.
            return (
                f" There is no interval. {self.n_boot_usable} of "
                f"{self.n_boot} {_plural('resample', self.n_boot)} came back "
                f"usable, and a percentile interval needs at least two. Run "
                f"this again with more resamples, such as 1000. Without an "
                f"interval no pair can be called separable."
            )
        dropped = self.n_boot - self.n_boot_usable
        return (
            f" There is no interval. {dropped} of {self.n_boot} "
            f"{_plural('resample', self.n_boot)} came back undefined, above "
            f"the {(1 - _MIN_USABLE_SHARE) * 100:.0f}% this reports through. "
            f"A resample that misses a comparison can leave a model unbeaten "
            f"inside it, and those resamples are the ones with the widest "
            f"ratings, so percentiles of the rest would understate the "
            f"spread. Without an interval no pair can be called separable."
        )

    def _too_few_decisive_sentence(self) -> str:
        """Said when too few of the units drawn carry a decisive result."""
        k, n = self.n_decisive, self.n_resampled
        conf = _level(self.confidence)
        if self.resample == "comparisons":
            unit = "comparison"
            means = "A tie carries none."
            fix = "Add more comparisons."
        else:
            unit = "item"
            means = (
                "An item carries one when some model won more than it lost "
                "on it."
            )
            fix = "Compare the models on more items."
        carry = "carries" if k == 1 else "carry"
        return (
            f" There is no interval. {k or 'None'} of the {n} "
            f"{_plural(unit, n)} {carry} a decisive result, and {_a(conf)} "
            f"interval needs at least {self.n_decisive_needed}. {means} With "
            f"fewer, a sign test cannot reject at {conf} even when one model "
            f"takes them all, and a bootstrap interval excludes zero too "
            f"often. Without an interval no pair can be called separable. "
            f"{fix}"
        )

    def _reference_sentence(self) -> str:
        anchor = f"{self.elo_base:g}" if self.is_elo else "0"
        return (
            f" Ratings are anchored on {self.reference} at {anchor}. Only "
            f"differences between models mean anything, and adding the same "
            f"amount to every rating would change nothing about the fit or "
            f"about which pairs separate."
        )

    def __str__(self) -> str:  # pragma: no cover
        return self.summary()


# The fewest items a slice needs before it is named as the worst. A thinner
# one that sits below the overall interval is called provisional. A human
# baseline on fewer clusters than this is too. Same count ScoreCI uses to
# call an estimate weak.
_THIN_SLICE = 30

# Why a slice has no alpha. Checked in this order, which is the opposite of
# the order rater_dropout uses. There, a rater whose removal leaves everyone
# agreeing is a finding worth stating over the item count. Here a slice with
# one item is too small to measure whatever else is true of it.
_NOTE_SLICE_ONE_ITEM = "one item, too few to measure agreement"
_NOTE_SLICE_NO_VARIANCE = (
    "human and judge used one label throughout, so alpha has no denominator"
)
# Checked after the two above. The slice has an alpha and no interval, and
# the reason is the data, so it is said whether or not resamples were asked
# for, the way identical_items is on the whole result.
_NOTE_SLICE_IDENTICAL = (
    "every item carries the same two labels, whichever side gave which, so "
    "every resample would be the same data and no interval is drawn"
)

# How each tie coding reads in a summary with a human baseline.
_BASELINE_TIE_WORDS = {
    "category": " Ties count as a label of their own on both sides.",
    "drop": " Ties are set aside as no label on both sides.",
}


# Krippendorff's lines were set for human coders. How closely a judge has to
# agree depends on what it is used for, so the judge's band sentence says so
# and gives no verdict of its own. Only the summary without a baseline
# prints it, since a baseline summary prints no band sentence.
_JUDGE_LINES = (
    " These lines were set for human coders, and how closely a judge has to "
    "agree depends on the decision it is used for. Calling judge_validation "
    "with a human_baseline measures the judge against a second human instead."
)


def _the_resamples(n: int) -> str:
    """How a sentence points back at the n resamples it just counted."""
    return "That is the resample" if n == 1 else "Those are the resamples"


def _set_aside(n: int, what: str, because: str) -> str:
    """One sentence counting the items a rule set aside, or nothing."""
    if not n:
        return ""
    verb = "was" if n == 1 else "were"
    return f" {n} {what}{_plural('item', n)} {verb} set aside because {because}."


@dataclass(frozen=True, eq=False)
class _SliceRows(_Result):
    """``by_slice`` as the slice rule reads it, one entry for each row.

    ``interval`` marks a slice with an interval of its own. ``fixed`` marks
    one whose items all carry the same two labels. No resample can move that
    alpha, so it has no interval and is read as it stands. A slice that is
    neither has nothing to place it with, and the rule passes over it.
    ``below`` marks a slice that sits wholly below the interval on the
    overall figure, and ``enough`` one with _THIN_SLICE items or more.
    """

    alpha: np.ndarray
    interval: np.ndarray
    fixed: np.ndarray
    below: np.ndarray
    enough: np.ndarray


@dataclass(frozen=True, eq=False)
class JudgeValidation(_Result):
    """How well an LLM judge's labels line up with human labels.

    ``agreement`` is Krippendorff's alpha between the two, so it is the same
    statistic ``rater_agreement`` reports and reads the same way. A judge is
    a rater. ``accuracy`` is the plain share of items where the two labels
    matched, reported beside it because people ask for it and because the
    gap between the two numbers is informative on its own. On a lopsided
    label set a judge that always guesses the common label scores high
    accuracy and no agreement at all.

    ``by_slice`` is the part worth reading. Judges track humans on the easy
    cases and come apart where the decision is close, so a good headline
    number routinely hides the failure. The table is sorted ascending, worst
    first. ``summary()`` and ``worst_slice`` name the lowest slice that holds
    at least 30 items and sits wholly below the interval on the overall
    figure, which means its own upper bound is under the overall lower bound.
    Its agreement falling below the overall interval is not enough, since a
    slice holds fewer items and its interval is wider. The slice named is not
    always the first row. A slice with a lower figure can hold too few items
    or have no interval, and the summary counts those it passed over. When
    only slices of fewer than 30 items sit below, ``worst_slice`` is None and
    the summary calls the lowest of them provisional. Beside a named slice
    it names or counts the thinner ones that sit below as well. A slice with
    a figure under the overall lower bound and no interval to place it with
    is named or counted too, whatever the other slices do.
    ``slice_is_distinguishable`` gives the rule in full, and how often it
    names a slice by chance.

    The result is frozen at the top level only. ``by_slice`` is a pandas
    frame, and pandas frames stay editable, so an edit to it changes this
    result's table. Each call builds a new frame that shares nothing with
    the caller's inputs. Copy it before editing it. ``==`` compares the
    frame cell by cell, and the hash leaves it out.

    The fields that start with ``baseline_`` are filled when a human
    baseline was given, and ``ties`` records its coding, ``"category"`` or
    ``"drop"``. ``ties`` is None without a baseline, and the baseline fields
    are then NaN or zero. ``baseline_judge_human`` and
    ``baseline_human_human`` are the two alphas on the same
    ``baseline_n_items`` items, and ``baseline_difference`` is the first
    minus the second. ``baseline_ci_low`` and ``baseline_ci_high`` are a
    percentile interval on that difference from resampling
    ``baseline_n_clusters`` clusters, and they are NaN when the interval is
    refused. ``baseline_n_boot_usable`` counts the resamples that left both
    alphas defined, out of ``n_boot``, which is the resample count for both
    intervals. ``baseline_n_no_judge_label``, ``baseline_n_too_few_humans``
    and ``baseline_n_judge_ties`` count the baseline items each rule set
    aside, in the order the rules ran. ``n_dropped_ties`` counts the headline
    items set aside because one side called it a tie, which happens only
    under ``ties="drop"``. ``n_dropped`` still counts the items with no
    label on a side, and an item with no label on one side and a tie on the
    other counts there.

    Without a baseline, ``summary()`` places the interval on ``agreement``
    against Krippendorff's conventional decision lines at 0.667 and 0.800,
    the same way ``rater_agreement`` does. After every band it says those lines were set
    for human coders, that how closely a judge has to agree depends on the
    decision it is used for, and that ``human_baseline`` measures the judge
    against a second human instead. It gives no verdict on the judge from
    the lines alone.

    With a baseline, ``summary()`` reads the interval on the difference and
    prints no band sentence. The conventional lines measure the judge
    against a fixed bar. The baseline measures it against a second human,
    which is the question those lines stand in for.

    ``identical_items`` is True when two or more items remain and all of
    them carry the same two labels, whichever side gave which. Every
    resample of those items is the same data, so no interval is drawn on
    ``agreement`` and ``ci_low`` and ``ci_high`` are NaN. No resample can
    move alpha then, so ``summary()`` reads alpha itself against the lines,
    and below a line it says alpha sits below it. A judge that inverts every
    label lands there. A slice in
    ``by_slice`` with the same property gets NaN bounds too, and its note
    says why. The slice rule reads its agreement as it stands, against the
    lower bound on the overall figure. The field was
    added in 0.7.0 with a default of False, so a result built by hand reads
    as before.

    ``n_shared_labels`` counts the distinct labels both the judge and the
    humans used on the items compared, read the way alpha reads them. At
    the nominal level a count of 0 means no item could match. With text
    labels that is almost always one grade written two ways, such as '1'
    and '01'. ``text_labels`` is True when any label compared is a string.
    With numbers there is no second spelling, since 1 and 1.0 are one
    label, so the summary says the two sides used different parts of the
    scale. Either way it says so before anything is read as disagreement
    over the rubric. Both fields were added in 0.7.0 with a default of
    None, which a result built by hand keeps. None for ``n_shared_labels``
    says nothing, and None for ``text_labels`` reads as text.

    When ``n_boot`` is below 2 / (1 - ``confidence``), 40 at 95%, and the
    summary prints an interval, it says each tail holds fewer than one
    resample.
    """

    agreement: float
    ci_low: float
    ci_high: float
    accuracy: float
    n_items: int
    n_dropped: int
    level: str
    by_slice: pd.DataFrame
    confidence: float = 0.95
    n_boot: int = 0
    n_boot_usable: int = 0
    n_dropped_ties: int = 0
    ties: Optional[str] = None
    baseline_judge_human: float = float("nan")
    baseline_human_human: float = float("nan")
    baseline_difference: float = float("nan")
    baseline_ci_low: float = float("nan")
    baseline_ci_high: float = float("nan")
    baseline_n_items: int = 0
    baseline_n_clusters: int = 0
    baseline_n_no_judge_label: int = 0
    baseline_n_too_few_humans: int = 0
    baseline_n_judge_ties: int = 0
    baseline_n_boot_usable: int = 0
    identical_items: bool = False
    n_shared_labels: Optional[int] = None
    text_labels: Optional[bool] = None

    @property
    def has_interval(self) -> bool:
        return self.ci_low == self.ci_low and self.ci_high == self.ci_high

    @property
    def has_baseline(self) -> bool:
        return self.ties is not None

    @property
    def has_baseline_interval(self) -> bool:
        return (
            self.baseline_ci_low == self.baseline_ci_low
            and self.baseline_ci_high == self.baseline_ci_high
        )

    @property
    def width(self) -> float:
        return self.ci_high - self.ci_low

    @property
    def slice_is_distinguishable(self) -> bool:
        """True when a slice of 30 items or more sits wholly below the
        interval on the overall figure.

        Something is always last in a table sorted by agreement, so being
        last is not a reason to name a slice. The rule reads every row of
        ``by_slice``. A slice sits below when its own interval ends under the
        lower bound on the overall figure. Its agreement falling under that
        bound is necessary and is not enough, because a slice holds a
        fraction of the items and its sampling error is wider. Cut three
        hundred homogeneous items into five slices of sixty and the lowest
        one drops under the overall lower bound most of the time.

        A slice whose items all carry the same two labels has no interval,
        because no resample can move its agreement. That figure is read as it
        stands, so the slice sits below when the figure is under the bound. A
        slice of items the humans all fail and the judge all passes is one.
        A slice with no interval for any other reason is passed over. When
        its figure is under the bound the summary names it, or counts it
        beside others like it, whichever slices sit below. A slice with a
        figure as low as the named one and an interval that reaches the bound
        is passed over too, and the summary names or counts it the same way.
        ``audit`` names the three lowest of each kind where the summary only
        counts them.

        When only slices of fewer than 30 items sit below, this is False and
        ``worst_slice`` is None. The summary then calls the lowest of them
        provisional, and ``audit`` gives a warning at most. When this is
        True, ``audit`` reads every slice it counts against the line it
        holds the judge to, and any one whose own interval does not sit
        wholly above that line is a critical finding. The slices of fewer
        than 30 items below the bound are named there as well, and when
        every counted slice clears the line they still turn the pass into
        that warning.

        The more slices there are, the more often one is named by chance. In
        ``examples/slice_naming_study.py`` the judge is equally accurate on
        every item, so every slice named is a false one. These are the shares
        of 1,000 simulated evals that named one, at 95% with two labels used
        equally often::

            slices    items in each    judge 85% accurate    95% accurate
                 5               30                  0.2%            0.1%
                10               30                  2.2%            0.6%
                20               30                  9.3%            3.6%
                40               30                 28.4%           14.2%
                10               50                  1.7%            0.6%

        That is above 5% at 20 slices with the 85% judge, and at 40 slices
        with either one. A lopsided label set is worse. With one label four
        times as common as the other and the 85% judge, a slice was named in
        6.8% of evals at 10 slices of 30 and 47.2% at 40. Nothing here adjusts
        for the number of slices, and larger slices do not cure it. With 100
        items in each of 40 slices the rate was 27.2%. So cut the items into
        a few slices, and when there are 10 or more, check a named slice on
        fresh items before acting on it.

        Thin slices are called provisional by chance far more often. With the
        85% judge one was in 2.3% of evals at 10 slices of 20 items, 16.9% at
        20 slices of 10 and 86.8% at 40 slices of 5.

        One slice is the whole dataset under another name, so it never
        qualifies. Without intervals there is nothing to place the slices
        against and the answer is False rather than a guess.
        """
        rows = self._slice_rows()
        return bool((rows.below & rows.enough).any())

    @property
    def worst_slice(self):
        """The slice worth investigating, or None when the data cannot say.

        The lowest one the rule in ``slice_is_distinguishable`` names, which
        is not always the first row of ``by_slice``. A slice above it in the
        table can hold too few items, or have no interval.
        """
        if not self.slice_is_distinguishable:
            return None
        return self.by_slice.iloc[self._lead_slice()]["slice"]

    @property
    def _provisional_slice(self):
        """The row of the lowest slice below the overall interval, when only
        slices of fewer than 30 items sit there, or None. The summary then
        calls it provisional. ``audit`` reads every thin slice there, beside
        larger ones too."""
        rows = self._slice_rows()
        if not rows.below.any() or (rows.below & rows.enough).any():
            return None
        return self.by_slice.iloc[self._lead_slice()]

    def _slice_rows(self) -> _SliceRows:
        """Every row of ``by_slice`` read against the overall interval.

        Without an interval on the overall figure, or with fewer than two
        slices, no row is below it. A table built by hand may have no note
        column, and then no slice is read as fixed. A missing note reads as
        no note. A table read back from CSV with convert_dtypes holds its
        empty notes that way.
        """
        table = self.by_slice
        if table.empty:
            nothing = np.zeros(0, dtype=bool)
            return _SliceRows(np.zeros(0), nothing, nothing, nothing, nothing)
        alpha = table["agreement"].to_numpy(dtype=float)
        top = table["ci_high"].to_numpy(dtype=float)
        interval = np.isfinite(alpha) & np.isfinite(top)
        noted = np.zeros(len(table), dtype=bool)
        if "note" in table.columns:
            noted = (table["note"] == _NOTE_SLICE_IDENTICAL).to_numpy(
                dtype=bool, na_value=False
            )
        fixed = np.isfinite(alpha) & ~interval & noted
        if self.has_interval and len(table) > 1:
            below = np.where(interval, top, np.where(fixed, alpha, np.inf))
            below = below < self.ci_low
        else:
            below = np.zeros(len(table), dtype=bool)
        return _SliceRows(
            alpha, interval, fixed, below,
            table["n_items"].to_numpy(dtype=float) >= _THIN_SLICE,
        )

    def _lead_slice(self) -> Optional[int]:
        """Which row of ``by_slice`` the slice sentence is about.

        The lowest slice that sits below the overall interval on 30 items or
        more. Without one, the lowest thinner slice that does. Without
        either, the lowest slice with an agreement figure, or None when no
        slice has one. The first row wins a tie.
        """
        rows = self._slice_rows()
        for among in (rows.below & rows.enough, rows.below,
                      np.isfinite(rows.alpha)):
            if among.any():
                at = np.flatnonzero(among)
                return int(at[np.argmin(rows.alpha[at])])
        return None

    def summary(self) -> str:
        head = self._head() + self._no_shared_label_sentence()
        # The tail sentence follows the first interval the summary prints.
        tails = _thin_tails(self.n_boot, self.confidence)
        if self.has_interval:
            head += tails
            tails = ""
        if self.has_baseline:
            baseline = self._baseline()
            if self.has_baseline_interval:
                baseline += tails
            return head + baseline + self._slice_sentence()
        return head + self._verdict() + self._slice_sentence()

    def _no_shared_label_sentence(self) -> str:
        """Said at the nominal level when the two sides share no label.

        Only with an alpha, since with one item or no variance the head
        already says why there is no number. Ordinal and interval read
        labels as numbers, where '1' and '01' are one label.
        """
        if (
            self.level != "nominal"
            or self.n_shared_labels != 0
            or self.agreement != self.agreement
        ):
            return ""
        opening = (
            " The judge and the humans used no label in common, so no item "
            "could match."
        )
        if self.text_labels is False:
            # 1 and 1.0 are one label, so numbers have no second spelling.
            return opening + (
                " The labels are numbers, so the two sides used different "
                "parts of the scale, such as 1 and 2 against 4 and 5. Check "
                "that both sides used the same scale before reading this as "
                "disagreement over the rubric."
            )
        return opening + (
            " That usually means the two sides wrote the same grade in "
            "different ways, such as '1' and '01'. Check how each side wrote "
            "the labels before reading this as disagreement over the rubric."
        )

    def _head(self) -> str:
        conf = _level(self.confidence)
        # The band sentence reads the bounds against these two lines.
        lines = (_ALPHA_FLOOR, _ALPHA_RELIABLE)
        alpha = _agree(self.agreement)
        accuracy = f" Plain accuracy is {_pct(self.accuracy)}."
        dropped = _set_aside(
            self.n_dropped, "", "one side had no label"
        ) + _set_aside(self.n_dropped_ties, "", "one side called it a tie")

        if self.agreement != self.agreement:  # NaN
            if self.n_items == 0:
                # Only a result built by hand gets here, since
                # judge_validation refuses data with no item left. With no
                # item there is no accuracy to print either.
                return (
                    f"Judge and human agreement is undefined ({self.level}, 0 "
                    f"items). No item has a label from both sides, so there "
                    f"is nothing to compare and no number to report. Label "
                    f"more items and run this again." + dropped
                )
            return self._undefined() + accuracy + dropped

        if self.has_interval:
            head = (
                f"Judge and human agree at alpha {alpha} "
                f"({conf} CI: {_agree(self.ci_low, lines)} to "
                f"{_agree(self.ci_high, lines)}, "
                f"{self.level}, {self.n_items} items)."
            )
        elif self.n_boot == 0:
            head = (
                f"Judge and human agree at alpha {alpha} "
                f"({self.level}, {self.n_items} items). No interval was "
                f"computed, so nothing here is placed against sampling error."
            )
        elif self.identical_items:
            # Nothing was drawn, because every resample would be the same
            # data. Saying resamples came back undefined would be false.
            head = (
                f"Judge and human agree at alpha {alpha} "
                f"({self.level}, {self.n_items} items). There is no interval "
                f"on that alpha. Every item carries the same two labels, "
                f"whichever side gave which, so every resample is the same "
                f"data and there is no spread to measure."
            )
        else:
            # The resamples were drawn and too few came back defined. Saying
            # nothing was computed would hide which ones are missing. They
            # are the unanimous ones, so the gap leans one way.
            undefined = self.n_boot - self.n_boot_usable
            head = (
                f"Judge and human agree at alpha {alpha} "
                f"({self.level}, {self.n_items} items). There is no interval "
                f"on that alpha. {undefined} of {self.n_boot} "
                f"{_plural('resample', self.n_boot)} left it undefined, above "
                f"the {(1 - _MIN_USABLE_SHARE) * 100:.0f}% this reports "
                f"through. {_the_resamples(undefined)} where every label was "
                f"the same, so percentiles of the rest would understate the "
                f"upper bound."
            )
        return head + accuracy + dropped

    def _undefined(self) -> str:
        """Why there is no alpha. Two causes, and the item count comes first.

        The same order the slice notes use. One item is too few to measure
        whatever else is true of it. With two or more items, alpha is
        undefined only when every label was the same.
        """
        if self.n_items < 2:
            return (
                f"Judge and human agreement is undefined ({self.level}, "
                f"{self.n_items} {_plural('item', self.n_items)}). One item "
                f"cannot carry a reliability estimate, so there is no number "
                f"to report and no interval around it. Label more items and "
                f"run this again."
            )
        return (
            f"Judge and human agreement is undefined ({self.level}, "
            f"{self.n_items} items). Every label that could be compared "
            f"was identical, so there is no disagreement to divide by. "
            f"This comes from both sides using one label throughout. It is "
            f"not perfect agreement."
        )

    def _verdict(self) -> str:
        """The band sentence, then what the lines were set for.

        Every branch of the band sentence gets the same two sentences after
        it, so none of them reads as a verdict on whether the judge can
        stand in for the humans.
        """
        if self.agreement != self.agreement:
            return ""
        band = _band_verdict(
            self.ci_low,
            self.ci_high,
            self.has_interval,
            "the judge's agreement with the humans",
            "",
        )
        if self.identical_items and not self.has_interval:
            # With no interval computed the head has not said why no
            # resample can move alpha, so the verdict says it.
            opening = "" if self.n_boot else (
                " Every item carries the same two labels, whichever side gave "
                "which, so every resample would be the same data."
            )
            band = _fixed_verdict(
                self.agreement, "the judge's agreement with the humans", "",
                band, opening,
            )
        band = _no_width_verdict(
            self.agreement, self.ci_low, self.ci_high, self.n_boot,
            self.n_boot_usable, self._record, band,
        )
        return band + _JUDGE_LINES

    @property
    def _record(self) -> str:
        """The items agreement was measured on, as the summary names them."""
        return f"{self.n_items} {_plural('item', self.n_items)}"

    def _baseline(self) -> str:
        """The judge against a second human, and what the data says about it.

        The verdict reads the interval on the difference and nothing else.
        Both alphas come from the same draws, so their separate intervals can
        overlap while the difference between them is well measured.
        """
        coding = _BASELINE_TIE_WORDS[self.ties]
        rules = self._baseline_rules()

        if self.baseline_difference != self.baseline_difference:  # NaN
            return self._baseline_undefined() + coding + rules

        # Each alpha is a line for the other, so two that differ never
        # print the same.
        judge_human = self.baseline_judge_human
        human_human = self.baseline_human_human
        figures = (
            f" Against the human baseline, on {self.baseline_n_items} items, "
            f"the judge agrees with the human labels at alpha "
            f"{_agree(judge_human, (human_human,))} and the humans agree with "
            f"each other at alpha {_agree(human_human, (judge_human,))}."
        )
        if not self.has_baseline_interval:
            return (
                figures
                + f" Judge-human minus human-human is "
                f"{_signed(self.baseline_difference)}."
                + coding + rules + self._baseline_refusal()
            )

        conf = _level(self.confidence)
        difference = (
            f" Judge-human minus human-human is "
            f"{_signed(self.baseline_difference)} ({conf} CI: "
            f"{_signed(self.baseline_ci_low)} to "
            f"{_signed(self.baseline_ci_high)}, "
            f"resampling {self.baseline_n_clusters} clusters)."
        )
        return (
            figures + difference + self._baseline_undefined_draws()
            + coding + rules + self._baseline_verdict()
        )

    def _baseline_undefined(self) -> str:
        """Why there is no difference. Three causes, the item count first.

        The same order _undefined uses. With no item left there is nothing to
        measure, and one item is too few to measure whatever else is true of
        it. With two or more, human-human alpha is undefined only when every
        human label was the same, and judge-human can only be undefined then
        too.
        """
        n = self.baseline_n_items
        if n == 0:
            return (
                " Against the human baseline, every item was set aside, so "
                "there is no difference to report and no verdict."
            )
        head = (
            f" Against the human baseline, human-human agreement is undefined "
            f"({self.level}, {n} {_plural('item', n)})."
        )
        if n < 2:
            return head + (
                " One item cannot carry a reliability estimate, so there is no "
                "difference to report and no interval around it. Have two or "
                "more humans grade more items and run this again."
            )
        return head + (
            " Every human label that could be compared was identical, so there "
            "is no disagreement to divide by and no difference to report. This "
            "comes from humans who used one label throughout. It is not "
            "perfect agreement."
        )

    def _baseline_rules(self) -> str:
        """What each set-aside rule took, in the order the rules ran."""
        n = self.baseline_n_too_few_humans
        if self.ties == "drop":
            too_few = "fewer than two humans gave a decisive label"
        else:
            pronoun = "it" if n == 1 else "them"
            too_few = f"fewer than two humans graded {pronoun}"
        text = (
            _set_aside(
                self.baseline_n_no_judge_label, "baseline ",
                "the judge gave no label",
            )
            + _set_aside(n, "baseline ", too_few)
            + _set_aside(
                self.baseline_n_judge_ties, "baseline ",
                "the judge's label was a tie",
            )
        )
        if self.baseline_n_judge_ties:
            # A judge that ties on the hard items is scored on the easy ones,
            # and nothing in the figures shows it.
            text += " The judge's own ties decide which items it is scored on."
        return text

    def _baseline_undefined_draws(self) -> str:
        dropped = self.n_boot - self.baseline_n_boot_usable
        if not dropped:
            return ""
        # The interval stands, so at least ten resamples were drawn and only
        # the number left out can be one.
        them = "it" if dropped == 1 else "them"
        return (
            f" {dropped} of {self.n_boot} resamples left an alpha undefined, "
            f"and the interval comes from the other "
            f"{self.baseline_n_boot_usable}. {_the_resamples(dropped)} where "
            f"every human label was the same, so leaving {them} out shifts "
            f"the interval in the judge's favour."
        )

    def _baseline_refusal(self) -> str:
        """Why there is no interval on the difference, in place of a verdict."""
        if self.n_boot == 0:
            return (
                " No interval was computed on the difference, so there is no "
                "verdict."
            )
        head = " There is no interval on the difference, and so no verdict."
        if self.baseline_n_clusters < 2:
            return head + (
                " The items that remain sit in one cluster, and resampling "
                "one cluster draws the same items every time."
            )
        dropped = self.n_boot - self.baseline_n_boot_usable
        return head + (
            f" {dropped} of {self.n_boot} {_plural('resample', self.n_boot)} "
            f"left an alpha undefined, above the "
            f"{(1 - _MIN_USABLE_SHARE) * 100:.0f}% this reports through. "
            f"{_the_resamples(dropped)} where every human label was the "
            f"same, so an interval from the rest would lean in the judge's "
            f"favour."
        )

    def _baseline_verdict(self) -> str:
        if self.baseline_ci_low > 0:
            verdict = (
                " The whole interval sits above zero, so the judge agrees with "
                "a human more than a second human does. A judge that sits "
                "nearer the middle of the human spread than a typical human "
                "does will score this way, so this does not show that the "
                "judge is better than a human."
            )
        elif self.baseline_ci_high < 0:
            verdict = (
                " The whole interval sits below zero, so the judge agrees with "
                "a human less than a second human does. On these items the "
                "judge is not a stand-in for a second human."
            )
        else:
            return (
                " The interval includes zero, so the data cannot show that the "
                "judge agrees with a human any more or less than a second "
                "human does. That does not mean it agrees equally well."
            )

        if self.baseline_n_clusters < _THIN_SLICE:
            verdict += (
                f" That interval rests on only {self.baseline_n_clusters} "
                f"clusters, so treat the verdict as provisional."
            )
        return verdict

    def _slice_sentence(self) -> str:
        if self.by_slice.empty:
            return ""

        if len(self.by_slice) < 2:
            return (
                " One slice is the whole dataset under another name, so "
                "there is nothing to compare it against."
            )

        if not self.has_interval:
            return (
                " Without an interval on the overall figure there is nothing "
                "to place the slices against, so the data cannot show that "
                "the judge does worse on any one slice. Do not read the top "
                "of the table as a failure."
            )

        if (
            self.slice_is_distinguishable
            or self._provisional_slice is not None
        ):
            return self._slice_below()
        return self._no_slice_below()

    def _slice_below(self) -> str:
        """The lowest slice below the overall interval, and the rows beside it.

        With 30 items or more it is named as the worst. With fewer it is
        called provisional. "Worst" is said only when no other slice has a
        figure as low. A slice with one that was passed over is counted, with
        the reason, so the sentence never contradicts the table.
        """
        rows, lead = self._slice_rows(), self._lead_slice()
        row = self.by_slice.iloc[lead]
        name, count = str(row["slice"]), int(row["n_items"])
        alpha, bottom = float(rows.alpha[lead]), self.ci_low
        others = np.arange(rows.alpha.size) != lead
        as_low = others & self._as_low_as(rows, lead)
        named = bool(rows.enough[lead])
        unplaced = self._unplaced(rows)
        aside = self._unplaced_aside(
            unplaced & ~as_low, "that bound", bool((unplaced & as_low).any())
        )
        over = self._passed(rows, lead)
        # A slice named alone further on has its figure printed. The bound
        # and the figure of this slice are read beside it, so each parts from
        # that figure unless the summary calls the two the same.
        beside = self._lone_figure(rows, unplaced & ~as_low)
        lower = tuple(
            figure for figure in self._lone_figure(rows, over)
            if not _no_change(alpha, figure, figure - alpha)
        )

        opening = "Worst slice" if named and not as_low.any() else "Slice"
        if rows.fixed[lead]:
            text = (
                f" {opening} {name!r} agrees at "
                f"{_agree(alpha, (bottom, *lower))} on {count} items, below "
                f"the {_agree(bottom, (alpha, *beside))} lower "
                f"bound on the overall figure. Every item in it carries the "
                f"same two labels, whichever side gave which, so no resample "
                f"can move that figure and it has no interval."
            )
        else:
            top = row["ci_high"]
            text = (
                f" {opening} {name!r} agrees at {_agree(alpha, lower)} on "
                f"{count} items, and its interval tops out at "
                f"{_agree(top, (bottom,))}, clear of the "
                f"{_agree(bottom, (top, *beside))} lower bound on the "
                f"overall figure."
            )
        if named:
            text += " The headline number is carried by the rest of the data."
        else:
            text += (
                f" That slice holds only {count} items, fewer than the "
                f"{_THIN_SLICE} a slice needs before it is named as the "
                f"worst, so treat the gap as provisional and grade more of "
                f"them before acting."
            )

        also = others & rows.below & (rows.enough == rows.enough[lead])
        text += self._also_below(also, named)
        if named:
            text += self._thin_below(rows.below & ~rows.enough & ~as_low)
        return text + self._passed_over(rows, lead, over, named) + aside

    def _lone_figure(self, rows: _SliceRows, among: np.ndarray) -> tuple:
        """The figure of the one slice in ``among``, or nothing when it holds
        none or several, since the summary then prints no figure of theirs."""
        return tuple(rows.alpha[among]) if among.sum() == 1 else ()

    def _unplaced(self, rows: _SliceRows) -> np.ndarray:
        """Which slices have a figure under the overall lower bound and no
        interval to place them with. A slice read as fixed is placed by its
        figure, so it is not one of them."""
        if not self.has_interval:
            return np.zeros(rows.alpha.size, dtype=bool)
        return ~(rows.interval | rows.fixed) & (rows.alpha < self.ci_low)

    def _unplaced_aside(self, unplaced: np.ndarray, bound: str,
                        more: bool = False) -> str:
        """The sentence on those slices, the same whatever else the summary
        says. One is named and several are counted. ``bound`` is how the
        count points at the overall lower bound. ``more`` is True when the
        summary has already spoken of another such slice, so the count is of
        the others.
        """
        at = np.flatnonzero(unplaced)
        if at.size == 0:
            return ""
        if at.size == 1:
            row = self.by_slice.iloc[at[0]]
            return (
                f" Slice {str(row['slice'])!r} agrees at "
                f"{_agree(float(row['agreement']), (self.ci_low,))} on "
                f"{int(row['n_items'])} items and has no interval to place it "
                f"with."
            )
        return (
            f" {at.size}{' other' if more else ''} slices have a figure below "
            f"{bound} and no interval to place them with."
        )

    @property
    def _counts_an_unplaced_slice(self) -> bool:
        """True when the summary counts a slice with a figure under the bound
        and no interval, and does not name it. ``audit`` then names it."""
        rows = self._slice_rows()
        unplaced = self._unplaced(rows)
        over = self._passed(rows, self._lead_slice())
        aside = (unplaced & ~over).sum()
        return bool(aside > 1 or ((unplaced & over).any() and over.sum() > 1))

    @property
    def _counted_wide_slices(self) -> np.ndarray:
        """Which slices the summary counts as passed over and does not name,
        when they do not sit below the overall interval and are not among
        the unplaced. Their own intervals reach the overall one. One with no
        interval lands here only when its figure is not under the bound,
        which takes a picked slice whose figure is above its own interval.
        ``audit`` names them. One passed over alone has its name in the
        summary."""
        rows = self._slice_rows()
        over = self._passed(rows, self._lead_slice())
        return (
            over & ~rows.below & ~self._unplaced(rows) & (over.sum() > 1)
        )

    def _passed(self, rows: _SliceRows, lead: Optional[int]) -> np.ndarray:
        """Which slices have a figure as low as the one the rule picked and
        were passed over for it. None when no slice sits below."""
        if not rows.below.any():
            return np.zeros(rows.alpha.size, dtype=bool)
        return self._as_low_as(rows, lead) & ~(
            rows.below & (rows.enough == rows.enough[lead])
        )

    def _as_low_as(self, rows: _SliceRows, lead: int) -> np.ndarray:
        """Which slices have a figure as low as this one, or lower.

        Two figures a few ulps apart are the same figure, by the rule
        _DROPOUT_ROUNDING_ULPS gives for two alphas.
        """
        alpha = rows.alpha[lead]
        slack = _DROPOUT_ROUNDING_ULPS * np.spacing(max(1.0, abs(alpha)))
        return rows.alpha <= alpha + slack

    def _also_below(self, also: np.ndarray, named: bool) -> str:
        """The other slices the rule places below the overall interval."""
        at = np.flatnonzero(also)
        if at.size == 0:
            return ""
        if at.size == 1:
            row = self.by_slice.iloc[at[0]]
            return (
                f" Slice {str(row['slice'])!r} sits below that bound too, on "
                f"{int(row['n_items'])} items."
            )
        size = "at least" if named else "fewer than"
        return (
            f" {at.size} other slices of {size} {_THIN_SLICE} items sit below "
            f"that bound too."
        )

    def _thin_below(self, thin: np.ndarray) -> str:
        """The slices under 30 items that sit below beside a named one, with
        a higher figure than its own. Those with a figure as low are counted
        as passed over instead."""
        at = np.flatnonzero(thin)
        if at.size == 0:
            return ""
        if at.size == 1:
            row = self.by_slice.iloc[at[0]]
            return (
                f" Slice {str(row['slice'])!r} sits below that bound as well "
                f"on {int(row['n_items'])} {_plural('item', row['n_items'])}, "
                f"fewer than the {_THIN_SLICE} a slice needs before it is "
                f"named."
            )
        return (
            f" {at.size} slices of fewer than {_THIN_SLICE} items sit below "
            f"that bound as well."
        )

    def _passed_over(self, rows, lead, over: np.ndarray, named: bool) -> str:
        """The slices with a figure as low that the rule did not pick, and
        why. A slice under 30 items is passed over only for a larger one."""
        at = np.flatnonzero(over)
        if at.size == 0:
            return ""
        thin = over & ~rows.enough & named
        reasons = [
            (thin, f"holds fewer than {_THIN_SLICE} items"),
            (over & ~thin & ~rows.interval, "has no interval"),
            (over & ~thin & rows.interval,
             "has an interval that reaches that bound"),
        ]
        given = [words for mask, words in reasons if mask.any()]
        if at.size > 1:
            why = given[-1]
            if len(given) > 1:
                why = f"{', '.join(given[:-1])} or {why}"
            return (
                f" {at.size} slices with figures as low or lower were passed "
                f"over, because each {why}."
            )
        row = self.by_slice.iloc[at[0]]
        count = int(row["n_items"])
        alpha = float(rows.alpha[lead])
        figure = float(row["agreement"])
        if _no_change(alpha, figure, figure - alpha):
            has = f"has the same figure on {count} items"
        else:
            has = (
                f"has a lower figure, {_agree(figure, (alpha,))} on {count} "
                f"items,"
            )
        return (
            f" Slice {str(row['slice'])!r} {has} and was passed over because "
            f"it {given[0]}."
        )

    def _no_slice_below(self) -> str:
        """Why no slice is named, when the overall figure has an interval."""
        rows, lead = self._slice_rows(), self._lead_slice()
        unplaced = self._unplaced(rows)
        if not (rows.interval | rows.fixed).any():
            bound = (
                f"the {_agree(self.ci_low)} lower bound on the overall figure"
            )
            return self._unplaced_aside(unplaced, bound) + (
                " No slice carries both an agreement figure and an interval, "
                "so the data cannot show that the judge does worse on any one "
                "slice. Do not read the top of the table as a failure."
            )

        row, bottom = self.by_slice.iloc[lead], self.ci_low
        aside = self._unplaced_aside(unplaced, "that bound")
        beside = self._lone_figure(rows, unplaced)
        alone = self._as_low_as(rows, lead).sum() == 1
        if rows.interval[lead] and alone and not row["ci_low"] > self.ci_high:
            top = row["ci_high"]
            low = _agree(bottom, (top, *beside))
            return (
                f" The lowest slice {str(row['slice'])!r} runs up to "
                f"{low if top == bottom else _agree(top, (bottom,))} against "
                f"a lower bound of {low} on the overall figure. The "
                f"two overlap, so the data cannot show that the judge does "
                f"worse on any one slice. That does not mean it does equally "
                f"well on all of them. Something is always last.{aside} Do "
                f"not read the top of the table as a failure."
            )

        # The lowest slice has no interval, ties with another, or runs
        # wholly above the overall interval. This much is true of them all.
        return (
            f" No slice can be placed below the {_agree(bottom, beside)} "
            f"lower bound on the overall figure, so the data cannot show that "
            f"the judge does worse on any one slice. That does not mean it "
            f"does equally well on all of them.{aside} Do not read the top of "
            f"the table as a failure."
        )

    def __str__(self) -> str:  # pragma: no cover
        return self.summary()


_POSITION_TESTED = "tested"
_POSITION_TOO_FEW = "too_few_to_test"
_POSITION_NOTHING_SCORED = "nothing_scored"
_POSITION_NO_FLIPS = "no_flips"


def _min_position_test(confidence: float) -> int:
    """The fewest decisive judgements at which any outcome can reject a half.

    All n to one side gives an exact two-sided p-value of 2 * 0.5 ** n, and
    the Clopper-Pearson bound at n of n is (tail) ** (1 / n) with tail half
    of 1 - confidence. Both clear the line at the same n. 6 at 95%, 5 at 90%
    and 8 at 99%.
    """
    tail = _complement(confidence) / 2
    n = 1
    while math.ldexp(1.0, -n) >= tail:
        n += 1
    return n


def _position_status(design: str, n_pairs_scored: int, n_decisive: int,
                     confidence: float) -> str:
    if design == "both_orders":
        if n_pairs_scored == 0:
            return _POSITION_NOTHING_SCORED
        if n_decisive == 0:
            return _POSITION_NO_FLIPS
    elif n_decisive == 0:
        return _POSITION_NOTHING_SCORED
    if n_decisive < _min_position_test(confidence):
        return _POSITION_TOO_FEW
    return _POSITION_TESTED


@dataclass(frozen=True, eq=False)
class PositionBias(_Result):
    """Whether the judge favours whichever output it saw first.

    Two designs answer this question and they answer it with different
    arithmetic, so ``design`` says which one the data turned out to be.

    ``"randomised"`` means the order was shuffled beforehand and few pairs or
    none were judged in both orders. Then the position-A win rate is tested
    against a half, with one judgement counted from each pair.

    ``"both_orders"`` means the same pair was judged twice, once each way.
    Then the headline is the consistency rate, the share of pairs where the
    judge named the same output both times, and the direction of the pairs
    it flipped on says whether the flipping was position or noise.

    ``position_a_ci_low`` and ``position_a_ci_high`` are the Clopper-Pearson
    interval on ``position_a_rate``, the exact binomial interval, so they
    agree about a half with the exact p-value printed beside them. In the
    randomised design they equal ``ci_low`` and ``ci_high``. In the
    both-orders design ``ci_low`` and ``ci_high`` are a Wilson interval on
    the consistency rate, and these are on the share of flips that went to
    the output shown first. Both designs decide on this interval.
    ``confidence`` is the level of every interval here, and the verdict
    agrees with the exact p-value at a threshold of 1 - ``confidence``.

    ``n_repeats`` counts the decisive judgements left out because their pair
    was already scored, since repeats of one pair are not independent.
    ``n_judgements`` counts every other judgement, ties included, so the two
    add up to the rows of the frame. In the randomised design
    ``n_judgements`` less ``n_ties`` is ``n_decisive``, one judgement for
    each pair scored, and that is the count the summary prints the win rate
    over. Until 0.7.0 ``n_judgements`` counted every row, and every decisive
    row went into the rate. ``n_repeats`` was added in 0.7.0 and defaults to
    0 on a result built by hand.

    ``status`` says whether the position test could give an answer.
    ``"tested"`` means it could. ``"too_few_to_test"`` means there were so
    few decisive judgements, or flips in the both-orders design, that no
    outcome could reject a half. All of them going to one position gives
    an exact p-value of 2 * 0.5 ** n, which needs n of at least 6 to fall
    below 0.05. The summary then says the check could not test position,
    and ``has_position_effect`` is False. ``"nothing_scored"`` means every
    judgement was a tie, or no pair run both ways could be scored.
    ``"no_flips"`` means the judge never flipped in a both-orders study.
    The field was added in 0.7.0. A result built by hand gets it worked out
    from its counts.
    """

    design: str
    estimate: float
    ci_low: float
    ci_high: float
    p_value: float
    position_a_rate: float
    n_a_wins: int
    n_decisive: int
    consistency_rate: float
    n_pairs: int
    n_pairs_scored: int
    n_judgements: int
    n_both_orders: int
    n_ties: int
    confidence: float = 0.95
    position_a_ci_low: float = float("nan")
    position_a_ci_high: float = float("nan")
    status: Optional[str] = None
    n_repeats: int = 0

    def __post_init__(self):
        if self.status is None:
            object.__setattr__(self, "status", _position_status(
                self.design, self.n_pairs_scored, self.n_decisive,
                self.confidence,
            ))

    @property
    def has_position_effect(self) -> bool:
        """True when the interval on the position-A rate clears a half.

        In the both-orders design this reads the direction of the flips, not
        the consistency rate, because an inconsistent judge and a
        position-biased one are different problems. Both designs decide on
        the interval their summary prints. It is Clopper-Pearson, which
        inverts the exact binomial test, so the verdict and the p-value
        printed beside it cannot disagree about a half. A Wilson interval
        here disagreed with that p-value in 188 of the 20,300 (n, k) cells up
        to n=200, always on the permissive side. When nothing was scored
        there is no interval, the summary prints none, and this is False.
        """
        if self.status == _POSITION_TOO_FEW:
            # Agrees with the summary at a level where the interval bound
            # lands on a half to within float error.
            return False
        if self.design == "both_orders":
            low, high = self.position_a_ci_low, self.position_a_ci_high
        else:
            low, high = self.ci_low, self.ci_high
        if not (low == low and high == high):
            return False
        return not (low <= 0.5 <= high)

    def summary(self) -> str:
        # With nothing scored there is no rate, so there is no verdict and
        # no count of ties left out of it.
        conf = _level(self.confidence)
        if self.design == "both_orders":
            if self.n_pairs_scored == 0:
                return self._both_orders_unscored()
            return self._both_orders(conf) + self._repeats() + self._ties()
        if self.n_decisive == 0:
            return self._randomised_unscored()
        return self._randomised(conf) + self._repeats() + self._ties()

    @property
    def _judged_once(self) -> bool:
        """True when no pair has a second judgement, tied or not."""
        return self.n_judgements + self.n_repeats <= self.n_pairs

    def _randomised(self, conf: str) -> str:
        # The verdict reads the interval against a half.
        half = (0.5,)
        opening = (
            "Each pair was judged once, so this reports the position-A win "
            "rate." if self._judged_once
            else "This counts one judgement from each pair and reports the "
            "position-A win rate."
        )
        head = (
            f"{opening} Position A won {_pct(self.position_a_rate, half)} of "
            f"{self.n_decisive} {_plural('judgement', self.n_decisive)} "
            f"({conf} CI: {_pct(self.ci_low, half)} "
            f"to {_pct(self.ci_high, half)}, exact binomial "
            f"{_p_value(self.p_value, self.confidence)})."
        )

        if self.status == _POSITION_TOO_FEW:
            verdict = self._too_few("judgement", "decisive judgements") + (
                " So this check could not test position. That does not mean "
                "the judge ignores position."
            )
        elif self.has_position_effect:
            side = "first" if self.position_a_rate > 0.5 else "second"
            verdict = (
                f" The interval clears 50%, so the judge favours whichever "
                f"output it sees {side}."
            )
        else:
            verdict = (
                " The interval includes 50%, so the data cannot show that "
                "position moved the judge. That does not mean the judge "
                "ignores position."
            )

        caveat = (
            " This assumes presentation order was randomised, which the data "
            "cannot confirm. If the same system sat in position A each time, "
            "the same number appears when that system is simply better."
        )
        return head + verdict + caveat + self._stray()

    def _randomised_unscored(self) -> str:
        opening = (
            "Each pair was judged once, so this would report the position-A "
            "win rate." if self._judged_once
            else "This would count one judgement from each pair and report "
            "the position-A win rate."
        )
        return (
            f"{opening} Every judgement was a tie, so there is no rate to "
            f"report and nothing here tests position." + self._stray()
        )

    def _repeats(self) -> str:
        n = self.n_repeats
        if not n:
            return ""
        pairs, were = ("a pair", "was") if n == 1 else ("pairs", "were")
        return (
            f" {n} repeat {_plural('judgement', n)} of {pairs} already "
            f"counted {were} left out, since repeats of one pair are not "
            f"independent."
        )

    def _stray(self) -> str:
        n = self.n_both_orders
        if not n:
            return ""
        verb = "was" if n == 1 else "were"
        return (
            f" {n} {_plural('pair', n)} {verb} also run in the reverse "
            f"order, too few to change which analysis applies."
        )

    def _both_orders_opening(self, reports: str) -> str:
        # The verb follows the pairs run both ways and the noun follows all
        # the pairs, as in "1 of 2 pairs was run".
        were = "was" if self.n_both_orders == 1 else "were"
        return (
            f"{self.n_both_orders} of {self.n_pairs} "
            f"{_plural('pair', self.n_pairs)} {were} run in both orders, so "
            f"this {reports} the consistency rate."
        )

    def _both_orders_unscored(self) -> str:
        return self._both_orders_opening("would report") + (
            " In every pair run both ways, the judge called a tie every time "
            "in at least one of the two orders, so no pair could be scored "
            "and there is no rate to report. Nothing here tests position."
        )

    def _both_orders(self, conf: str) -> str:
        head = self._both_orders_opening("reports") + (
            f" The judge named the same output under both orderings on "
            f"{_pct(self.consistency_rate)} of {self.n_pairs_scored} "
            f"{_plural('pair', self.n_pairs_scored)} ({conf} CI: "
            f"{_pct(self.ci_low)} to {_pct(self.ci_high)})."
        )

        if self.n_decisive == 0:
            return head + (
                " It never flipped, so there is no direction to test and "
                "nothing here points at position."
            )

        # The verdict reads the interval against a half.
        half = (0.5,)
        direction = (
            f" Of the {self.n_decisive} {_plural('pair', self.n_decisive)} "
            f"it flipped on, {self.n_a_wins} "
            f"went to whichever output was shown first "
            f"({_pct(self.position_a_rate, half)}, {conf} CI: "
            f"{_pct(self.position_a_ci_low, half)} to "
            f"{_pct(self.position_a_ci_high, half)}, exact binomial "
            f"{_p_value(self.p_value, self.confidence)})."
        )

        if self.status == _POSITION_TOO_FEW:
            verdict = self._too_few("flip", "flips") + (
                " So this check could not test the direction of the flips. "
                "That does not mean the judge is free of position bias. "
                "Inconsistency is its own problem and does not become "
                "position bias without a direction."
            )
        elif self.has_position_effect:
            side = "first" if self.position_a_rate > 0.5 else "second"
            verdict = (
                f" The flips have a direction, so this is position bias "
                f"rather than an unsteady judge. It reaches for whatever it "
                f"sees {side}."
            )
        else:
            verdict = (
                " That share is not clear of 50% at this many flips, so the "
                "data cannot show that the flips have a direction. That does "
                "not mean the judge is free of position bias. Inconsistency "
                "is its own problem and does not become position bias "
                "without a direction."
            )
        return head + direction + verdict

    def _too_few(self, noun: str, needed: str) -> str:
        """Why no outcome of this many could clear a half."""
        n = self.n_decisive
        every = "it" if n == 1 else f"every {noun}" if noun == "flip" else "every one"
        return (
            f" At {n} {_plural(noun, n)} no outcome can clear 50% at "
            f"{_level(self.confidence)}. If {every} went to one position, the "
            f"exact binomial test would give "
            f"{_p_value(2.0 ** (1 - n), self.confidence)}, and it needs at "
            f"least {_min_position_test(self.confidence)} {needed} to reject "
            f"a half."
        )

    def _ties(self) -> str:
        n = self.n_ties
        if not n:
            return ""
        were, are, a = ("was", "is", "a ") if n == 1 else ("were", "are", "")
        return (
            f" {n} {_plural('judgement', n)} {were} {a}{_plural('tie', n)} "
            f"and {are} left out of the rates above."
        )

    def __str__(self) -> str:  # pragma: no cover
        return self.summary()


# What became of each logistic fit in LengthBias. audit reads these codes,
# so they are spelled once, here.
_FIT_FITTED = "fitted"
_FIT_TOO_FEW_PAIRS = "too_few_pairs"
_FIT_NO_OUTCOME_VARIATION = "no_outcome_variation"
_FIT_NO_PREDICTOR_VARIATION = "no_predictor_variation"
_FIT_COMPLETE_SEPARATION = "complete_separation"
_FIT_QUASI_SEPARATION = "quasi_separation"
_FIT_NOT_CONVERGED = "not_converged"
_FIT_NOT_RUN = "not_run"
_FIT_SEPARATED = frozenset({_FIT_COMPLETE_SEPARATION, _FIT_QUASI_SEPARATION})

# The hedge after every disagreement-model reading, fitted or not.
_LENGTH_CAVEAT = (
    " Holding the human verdict fixed strips the part of the length-quality "
    "link the human labels capture, and it does not remove the rest, since a "
    "binary label is a coarse measure of quality. Read this as an indication "
    "rather than as proof."
)


def _as_sentence(note: str) -> str:
    """A fit note, which is written lower case, as a sentence of its own."""
    return note[:1].upper() + note[1:] + "."


def _note_sentence(note: str) -> str:
    """A fit note as a sentence with a space in front, or nothing when a
    result built by hand carries no note."""
    return f" {_as_sentence(note)}" if note else ""


def _toward(direction: int, opening: str, by_chance: bool = False) -> str:
    """The sentence that says which way a separated fit runs, or nothing
    when the direction was not recorded. A split a judge that ignores length
    makes too often is not called the strongest association, since the
    sentence after it says the data cannot show one."""
    if direction == 0:
        return ""
    side = "longer" if direction > 0 else "shorter"
    if by_chance:
        return f" {opening.format(side=side)} with no pair out of order."
    return (
        f" {opening.format(side=side)} with no pair out of order, which is as "
        f"strong an association with length as these pairs can show."
    )


# An odds ratio past this, or under one over it, prints as past it. A fit
# close to a clean split can have a bound of 1e20, and its digits would claim
# a precision the data do not have.
_MOST_ODDS = 1e6


def _odds_of(log_odds: float) -> float:
    """The odds ratio of a log-odds, infinite past the largest float."""
    with np.errstate(over="ignore"):
        return float(np.exp(log_odds))


def _odds_shown(odds: float, lines=()) -> str:
    """An odds ratio as the length summary prints it."""
    if odds > _MOST_ODDS:
        return "over 1000000"
    if odds < 1 / _MOST_ODDS:
        return "under 0.000001"
    return _odds(odds, lines)


def _split_by_chance(p_value: float, confidence: float) -> bool:
    """A separated fit that a judge ignoring length makes too often to count.

    ``p_value`` is the exact chance of a split this clean, given how many
    outcomes of each kind there are. The split counts as evidence only when
    that is at most 1 - confidence. NaN, which a result built by hand
    carries, says nothing either way and reads as before.
    """
    return bool(p_value == p_value and p_value > _complement(confidence))


@dataclass(frozen=True, eq=False)
class LengthBias(_Result):
    """Two logistic fits on the same length difference, and they answer
    different questions.

    The first regresses judge preference on the length difference between
    the two answers. A positive coefficient says the judge goes for the
    longer answer, and on its own that is not bias, because longer answers
    may be better.

    The second regresses judge-human disagreement on the same length
    difference, oriented by what the humans picked, so a positive
    coefficient says the judge breaks with the humans on the pairs where the
    humans went short. Holding the human verdict fixed removes the part of
    the length-quality link the human labels capture. It does not remove the
    rest. A binary human label is a coarse measure of quality and the length
    difference still carries quality information the label missed, so on a
    corpus where length tracks quality closely this coefficient stays
    positive for a judge with no length preference at all. It is the sharper
    of the two and it is not a clean separation.

    Both fits measure association. A coefficient clear of zero, or a fit
    with no finite slope, shows that the judge's choices line up with
    length. It does not show that length caused them.

    ``status`` and ``disagreement_status`` say what became of each fit, and
    ``note`` and ``disagreement_note`` say it in words. The codes are
    ``"fitted"``, ``"too_few_pairs"`` (fewer than three pairs, where no
    slope can be estimated), ``"no_outcome_variation"``,
    ``"no_predictor_variation"``, ``"complete_separation"``,
    ``"quasi_separation"`` and ``"not_converged"``. The disagreement fit is
    ``"not_run"`` without human labels. Only ``"fitted"`` carries a finite
    coefficient, interval and p-value. Everything else leaves them NaN.

    ``ci_low`` and ``ci_high`` are the profile likelihood interval on the
    slope, and ``p_value`` is from the likelihood ratio test of a slope of
    zero. The interval is that test inverted, so it leaves out zero exactly
    when the p-value is below 1 - ``confidence``. The disagreement fields
    are the same for the second fit. Until 0.7.0 both were Wald figures. The
    Wald standard error grows faster than the slope as the picks near a
    clean split, so a Wald interval could take in zero on the strongest
    associations.

    Both fits read the size of the length gap. A judge that prefers the
    longer answer by the same margin at every gap gives them little to
    read, and they can miss it. ``longer_rate``, the share of pairs on which
    the judge picked the longer answer, is the figure for that, and the
    summary always prints it.

    The two separation codes mean the outcome is perfectly ordered by the
    length difference, with at most a tie at the cut, so the likelihood
    keeps rising as the slope grows and no finite slope maximises it. That
    is the strongest association with length the data can show, and it is
    not a failed or empty result. ``separation_direction`` and
    ``disagreement_separation_direction`` say which way the slope runs off,
    1 toward the longer answer and -1 toward the shorter, on the same sign
    convention as the coefficients. They are 0 for every other status.

    On a few pairs a judge that ignores length splits them this cleanly by
    chance. ``separation_p_value`` and ``disagreement_separation_p_value``
    give the exact chance. Take n pairs with k outcomes of one kind, picks
    of A for the first fit and breaks with the humans for the second. A
    judge whose outcomes do not depend on length puts any k of the n pairs
    on that side with equal chance, and the figure is the share of those
    placements that split along the length difference as cleanly as the
    fit did, either way round. With distinct differences it is
    2 / C(n, k). Tied differences are counted exactly. A separated fit is
    evidence of an association only when its figure is at most
    1 - ``confidence``. Otherwise the summary gives the figure and says the
    data cannot show that the outcomes follow length. Both are NaN for
    every other status. They were added in 0.7.0 with a default of NaN, and
    a separated result built by hand without them reads as before.

    ``confidence`` is the level of both intervals. Lengths are reported as
    characters, whatever unit they were measured in. The summary prints an
    odds ratio above a million as "over 1000000" and one below a millionth
    as "under 0.000001". The fields keep the figures.
    """

    coefficient: float
    ci_low: float
    ci_high: float
    p_value: float
    sd_difference: float
    note: str
    disagreement_coefficient: float
    disagreement_ci_low: float
    disagreement_ci_high: float
    disagreement_p_value: float
    disagreement_sd_difference: float
    disagreement_note: str
    n: int
    n_disagreements: int
    longer_rate: float
    has_human: bool
    confidence: float = 0.95
    status: str = _FIT_FITTED
    separation_direction: int = 0
    disagreement_status: str = _FIT_NOT_RUN
    disagreement_separation_direction: int = 0
    separation_p_value: float = float("nan")
    disagreement_separation_p_value: float = float("nan")

    @property
    def separated(self) -> bool:
        """True when the preference fit has no finite slope because the
        length difference orders the judge's choices."""
        return self.status in _FIT_SEPARATED

    @property
    def disagreement_separated(self) -> bool:
        """True when the disagreement fit has no finite slope because the
        length difference orders the disagreements."""
        return self.disagreement_status in _FIT_SEPARATED

    @property
    def odds_ratio_per_sd(self) -> float:
        """What one standard deviation of extra length does to the odds.

        The raw coefficient is a log-odds per character, which nobody can
        read. This puts it on a step the data actually contains.
        """
        return _odds_of(self.coefficient * self.sd_difference)

    @property
    def disagreement_odds_ratio_per_sd(self) -> float:
        return _odds_of(
            self.disagreement_coefficient * self.disagreement_sd_difference
        )

    def summary(self) -> str:
        return self._preference() + self._disagreement()

    def _preference(self) -> str:
        conf = _level(self.confidence)
        if self.coefficient != self.coefficient:  # NaN
            if self.separated:
                return self._unbounded_preference()
            return (
                f"No judge preference model was fitted "
                f"({self.n} {_plural('pair', self.n)})."
                f"{_note_sentence(self.note)} "
                f"The judge picked the longer answer on "
                f"{_pct(self.longer_rate)} of pairs."
            )

        step = _figure(self.sd_difference, 0)
        sd = self.sd_difference
        head = (
            f"In the judge preference model, {step} "
            f"{_plural('character', float(step))} of extra length "
            f"multiplies the odds the judge picks "
            f"that answer by {_odds_shown(self.odds_ratio_per_sd)} ({conf} "
            f"CI: {_odds_shown(_odds_of(self.ci_low * sd), (1.0,))} to "
            f"{_odds_shown(_odds_of(self.ci_high * sd), (1.0,))}, "
            f"{_p_value(self.p_value, self.confidence)}, {self.n} pairs). It "
            f"picked the longer answer on {_pct(self.longer_rate)} of pairs."
        )

        if self.ci_low <= 0 <= self.ci_high:
            return head + (
                " The interval includes an odds ratio of 1, so the data "
                "cannot show that length moved the judge. That does not mean "
                "length plays no part in its choices. The model reads the "
                "size of the gap, so it can miss a judge that favours the "
                "longer answer as often at a small gap as at a large one. "
                "The share of longer picks above is the figure to read for "
                "that."
            )
        if self.coefficient > 0:
            return head + (
                " A positive coefficient here is not bias on its own, because "
                "longer answers may simply be better."
            )
        # The two signs do not read the same way, so they do not get the
        # same sentence. The excuse that saves a positive coefficient is
        # that length carries quality, and it does not run in reverse.
        return head + (
            " A negative coefficient is harder to explain away than a "
            "positive one. Length can track quality, so a preference for "
            "long answers may be reading real content. Brevity rarely "
            "tracks quality in the same way, so a preference for short "
            "answers usually points at the judge."
        )

    def _disagreement(self) -> str:
        conf = _level(self.confidence)
        if not self.has_human:
            return (
                " Without human labels there is no second model, so this "
                "cannot separate a length preference from longer answers "
                "being better. Supply human_preferences to get the sharper "
                "of the two."
            )

        if self.disagreement_coefficient != self.disagreement_coefficient:
            if self.disagreement_separated:
                return self._unbounded_disagreement()
            return (
                f" No disagreement model was fitted "
                f"({self.n_disagreements} "
                f"{_plural('disagreement', self.n_disagreements)})."
                f"{_note_sentence(self.disagreement_note)}"
            )

        step = _figure(self.disagreement_sd_difference, 0)
        sd = self.disagreement_sd_difference
        n = self.n_disagreements
        head = (
            f" In the disagreement model, judge-human disagreement is fitted "
            f"against the same length difference, oriented by what the humans "
            f"picked, and {step} {_plural('character', float(step))} "
            f"multiplies the odds the judge breaks with them by "
            f"{_odds_shown(self.disagreement_odds_ratio_per_sd)} ({conf} CI: "
            f"{_odds_shown(_odds_of(self.disagreement_ci_low * sd), (1.0,))} "
            f"to "
            f"{_odds_shown(_odds_of(self.disagreement_ci_high * sd), (1.0,))}, "
            f"{_p_value(self.disagreement_p_value, self.confidence)}, "
            f"{n} {_plural('disagreement', n)})."
        )

        if self.disagreement_ci_low <= 0 <= self.disagreement_ci_high:
            verdict = (
                " That interval includes an odds ratio of 1, so the data "
                "cannot show that the judge breaks with the humans toward "
                "longer or shorter answers. That does not mean it follows "
                "them on length."
            )
        elif self.disagreement_coefficient > 0:
            verdict = (
                " The judge departs from the humans in the direction of "
                "length."
            )
        else:
            # The predictor is the length the humans passed over minus the
            # one they picked, so a negative coefficient is the judge
            # breaking with them on the pairs where the humans went long.
            verdict = (
                " The judge departs from the humans in the direction of "
                "brevity."
            )

        return head + verdict + _LENGTH_CAVEAT

    def _unbounded_preference(self) -> str:
        """The preference fit with no finite slope, read as the finding it
        is. The outcome is perfectly ordered by length difference, which is
        as strong as an association gets, so it must not read as a fit that
        found nothing. On pairs so few that a judge ignoring length splits
        them this cleanly too often, it says so and gives no reading."""
        by_chance = _split_by_chance(self.separation_p_value, self.confidence)
        head = (
            f"The judge preference model has no finite slope ({self.n} "
            f"{_plural('pair', self.n)}). {_as_sentence(self.note)} The "
            f"judge picked the longer answer on {_pct(self.longer_rate)} of "
            f"pairs."
            + _toward(
                self.separation_direction,
                "Its choices run toward the {side} answer", by_chance,
            )
        )
        if by_chance:
            return head + (
                f" A judge that ignores length splits the pairs this cleanly "
                f"with exact probability "
                f"{_p_value(self.separation_p_value, self.confidence)}, given "
                f"how often it picked A, so the data cannot show that "
                f"its choices follow length. That does not mean they ignore "
                f"it."
            )
        return head + (
            " That is an association. It does not show that length caused "
            "the choice."
        )

    def _unbounded_disagreement(self) -> str:
        """The disagreement fit with no finite slope. Same reading as
        _unbounded_preference, and the same hedge as a fitted
        disagreement model. A split a judge ignoring length makes too often
        gets no reading, and so no hedge on one."""
        n = self.n_disagreements
        p_value = self.disagreement_separation_p_value
        by_chance = _split_by_chance(p_value, self.confidence)
        head = (
            f" The disagreement model has no finite slope ({n} "
            f"{_plural('disagreement', n)}). "
            f"{_as_sentence(self.disagreement_note)}"
            + _toward(
                self.disagreement_separation_direction,
                "The judge breaks with the humans toward the {side} answer",
                by_chance,
            )
        )
        if by_chance:
            return head + (
                f" A judge that ignores length breaks with the humans this "
                f"cleanly with exact probability "
                f"{_p_value(p_value, self.confidence)}, given how "
                f"often it broke with them, so the data cannot show that its "
                f"disagreements follow length. That does not mean they ignore "
                f"it."
            )
        return head + (
            " That is an association. It does not show that length caused "
            "the disagreement."
            + _LENGTH_CAVEAT
        )

    def __str__(self) -> str:  # pragma: no cover
        return self.summary()


def _article(figure: str) -> str:
    """"a" or "an" before a printed figure, by how the figure is read aloud.

    Among number words only eight, eleven, eighteen and eighty open with a
    vowel sound, so 8, 11, 18, 80 to 89, 800 and 8,000 take "an", and so do
    8.5, 11% and 18,000. Every other figure takes "a". That includes 1,
    since "one" opens with a "w" sound, and a sign, read as "minus" or
    "plus". A whole part of four or more digits is read in groups of three,
    so its leading group decides. A figure in scientific notation is read
    by its mantissa, so 8e-300 takes "an".
    """
    if figure[:1] in ("-", "+"):
        return "a"
    mantissa = figure.split("e")[0]
    whole = "".join(ch for ch in mantissa.split(".")[0] if ch.isdigit())
    if not whole:
        return "a"
    lead = str(int(whole[: len(whole) % 3 or 3]))
    return "an" if lead.startswith("8") or lead in ("11", "18") else "a"


def _a(figure: str) -> str:
    """A figure with its article in front, such as "an 8"."""
    return f"{_article(figure)} {figure}"


def _points(x: float) -> str:
    """A difference as points of pass rate, trimmed of trailing zeros.

    One decimal place, so 5 and 12.5. A nonzero difference never prints as
    0 and one short of 100 points never prints as 100, by the rule in
    _figure, so 0.0004 is 0.04.
    """
    return _trimmed(_figure(x, 1, scale=2, lines=(1.0, -1.0)))


# The decimal context _rate rounds in. These are the decimal module's
# default settings, which its outputs were computed and checked under. They
# are written out here rather than read from the caller's context or from
# decimal.DefaultContext, either of which a caller can change.
_RATE_CONTEXT = Context(
    prec=28,
    rounding=ROUND_HALF_EVEN,
    Emin=-999999,
    Emax=999999,
    capitals=1,
    clamp=0,
    flags=[],
    traps=[InvalidOperation, DivisionByZero, Overflow],
)


def _rate(x: float) -> str:
    """A rate as a percentage, trimmed of trailing zeros.

    One decimal place, except where that would print a rate at an end of the
    scale it has not reached. A positive rate that rounds to 0% prints with
    two significant figures, so 0.0004 is 0.04%. A rate below 1 that rounds
    to 100% prints its gap from 100% to two significant figures, so 0.9996
    is 99.96%. The gap is rounded and taken from 100 in decimal arithmetic,
    since doing that in floats can round the gap away.

    The decimal work runs in a copy of _RATE_CONTEXT. The caller's decimal
    context does not change the result, and gets no flags from it. A rate
    of -0.0 prints as 0%, and a negative rate that rounds to 0% keeps its
    sign and two significant figures, so no nonzero rate prints as zero.
    """
    # Adding 0.0 turns -0.0 into 0.0 and leaves every other value alone.
    shown = round(x * 100, 1) + 0.0
    if x != 0 and shown == 0:
        with localcontext(_RATE_CONTEXT):
            return _decimal_percent(_two_figures(Decimal(float(x))).scaleb(2))
    if x < 1 and shown == 100:
        with localcontext(_RATE_CONTEXT):
            # 1 - x is exact in floats here, since x is within a factor of
            # two of 1.
            gap = _two_figures(Decimal(1.0 - float(x))).scaleb(2)
            return _decimal_percent(100 - gap)
    return f"{shown:g}%"


def _two_figures(x: Decimal) -> Decimal:
    """x rounded to two significant figures, half to even as round() does."""
    return x.quantize(
        Decimal(1).scaleb(x.adjusted() - 1), rounding=ROUND_HALF_EVEN
    )


def _decimal_percent(x: Decimal) -> str:
    """A decimal as a percentage, written out in full and trimmed, or in
    scientific notation past _MOST_PLACES decimal places."""
    return _written_out(x) + "%"


def _independent_way(baseline: float, difference: float) -> Optional[str]:
    """Which way an independent difference of this size is sized.

    "rise" when the second pass rate stays at or below 1, as the published
    two-proportion tables state it. "drop" when only a drop fits. "either"
    on a baseline of exactly a half, where the two are the same calculation.
    None when neither fits between 0 and 1. min_sample_size, the reference
    price in the power summary and audit all follow this one rule.
    """
    if baseline + difference <= 1.0:
        return "either" if baseline == 0.5 else "rise"
    if baseline - difference >= 0.0:
        return "drop"
    return None


# Below this many pairs the normal approximation behind a paired power
# figure can be far from the exact power of the test evalaudit runs.
_FEW_PAIRS = 12

# The settings examples/mcnemar_power_study.py swept at 80% power and a 5%
# level, where the shipped test fell short of the formula every time. Only
# there does the paired summary give the shortfall a direction.
_MEASURED_PAIRS = (_FEW_PAIRS, 2000)
_MEASURED_RATES = (0.02, 0.9)


def _point_count(x: float) -> str:
    """A difference in points with its unit, such as "4 points"."""
    figure = _points(x)
    return f"{figure} {_plural('point', float(figure))}"


# The most decimal places on the points scale a difference is printed to,
# to show it apart from the reference difference beside it. Two floats more
# than rounding apart part well before this.
_MOST_PARTING_PLACES = 40


def _points_to(x: float, places: int) -> str:
    """A difference in points at a number of places, trimmed of trailing
    zeros.

    At one place this is :func:`_points`. At more it rounds the shortest
    decimal that gives x half to even in _RATE_CONTEXT, which is how audit
    prints an effect at more than one place, so the two print one way.
    """
    if places == 1:
        return _points(x)
    with localcontext(_RATE_CONTEXT):
        value = Decimal(repr(float(x))).scaleb(2).quantize(
            Decimal(1).scaleb(-places), rounding=ROUND_HALF_EVEN
        )
    return _trimmed(format(value, "f"))


@dataclass(frozen=True, eq=False)
class PowerResult(_Result):
    """What an eval of a given size could find, or the size a target needs.

    One relation solved in two directions. ``solved_for`` says which, either
    ``"difference"`` from :func:`evalaudit.detectable_effect` or ``"n"``
    from :func:`evalaudit.min_sample_size`.

    ``n`` is the number of paired comparisons in a paired design and the
    total number of items across both groups in an independent one, which
    is the convention ``ComparisonResult`` already uses.

    ``attainable`` is False when no difference reaches the requested power
    at this size on the normal approximation. For a paired design
    ``difference`` is then the figure the arithmetic returns even though it
    sits above the discordance rate, which is the ceiling a paired
    difference cannot pass. The shipped test can still reach the power at a
    difference equal to the rate, where every discordant pair falls one
    way, as on 220 pairs at a 5% rate and a 1% level. The summary then says
    so, gives the shipped test's power there, and says its power is lower
    at any smaller difference. audit reads the same figure. An effect
    equal to a supplied or measured rate is reached there, and one equal to
    an assumed rate gets a warning, since the figure holds only at a rate
    of exactly the one assumed. When no
    difference of any size reaches the power at this many pairs, whatever
    the rate, there is no such figure and ``difference`` is NaN. That
    includes an eval with too few pairs for McNemar's test to reject, fewer
    than 6 at a 5% level. It also includes one where the normal
    approximation finds nothing at any rate while the shipped test can
    reject, as on 21 to 23 pairs at a level of 1e-6, and the summary then
    says the limit is the approximation's. It is NaN too at a discordance
    rate of 1, where every pair is discordant, when the test rejects on no
    table of that many pairs. That happens only at a level between about
    1.2e-7 and 1.6e-6, on a few counts from 25 up. For an independent
    design neither a rise nor a drop reaches the power on that
    approximation, there is no such figure, and ``difference`` is NaN. The
    score interval, and at times a plain winner, can still reach the power
    there, as on 32 items at 95% power. So the summary says the limit is the
    approximation's. On an even total it says whether a plain winner reaches
    the power at the largest change, and on an odd one that this is not
    worked out.

    ``discordance_assumed`` is True when no discordance rate was supplied
    and the default of 30% stood in. The summary says so every time. It
    calls it a conservative stand-in only beside the normal approximation's
    figures for a difference below the rate, which a lower rate makes no
    larger. Beside a power of the shipped test at a rate of exactly 30% it
    does not, since a lower true rate can give that test less power.
    Nothing here assumes that rate quietly.

    ``n_per_group`` is the group size the arithmetic ran at, n / 2 for an
    independent design. On an odd total that is a half, such as 50.5 for
    101 items. The summary never prints a half item. It says the items
    split 50 and 51.

    The power is for a named test. Paired, it is McNemar's test. Independent,
    it is the pooled two-proportion z test. The summary names the test and
    the interval the verdict in compare_paired and audit reads instead. On
    an independent design that is the score interval, and a plain winner
    also needs Fisher's exact test, as ``plain_winner_power`` below says.

    ``direction`` says which way an independent ``difference`` runs from
    the baseline. It is "rise", "drop", or "either" on a baseline of exactly
    a half, where the two are the same. It is None for a paired design,
    where McNemar treats both ways alike, and when nothing is attainable.
    From detectable_effect it is the way with the smaller difference. From
    min_sample_size it is a rise when one fits and a drop otherwise.

    ``rise`` and ``drop`` are the smallest rise and the smallest drop that
    reach the requested power, from detectable_effect on an independent
    design. Either is NaN when no change that way reaches it on the normal
    approximation before the pass rate hits 100% or 0%. Both are None
    elsewhere.

    ``shipped_power`` is the power of the shipped McNemar test at the
    effect at issue, summed over the tables the eval could produce. audit's
    power finding sets it where it prints that power beside the summary
    and the eval falls short of the target or the rate was assumed. It is
    None from detectable_effect and min_sample_size.

    ``plain_winner_power`` is the chance that compare_independent names a
    plain winner at the independent figure, summed over every table two
    equal groups could produce. A plain winner needs the score interval to
    clear zero and Fisher's exact test to reject as well, so it comes up
    less often than the interval clears zero. From detectable_effect it is
    at the smallest difference, and from min_sample_size at the size and
    difference. It is None on a paired design, on an odd total, above
    10,000 items per group and when nothing is attainable. On an odd total
    and above 10,000 items per group the summary says the figures are the
    interval's and that the chance of a plain winner is not worked out. That
    chance can be above or below the figures. Where nothing is attainable on
    an even total the summary says whether a plain winner reaches the power
    at the largest change. The field was added in 0.7.0, last, with a
    default.
    """

    difference: float
    n: int
    baseline: float
    power: float
    alpha: float
    paired: bool
    solved_for: str
    attainable: bool
    discordance_rate: Optional[float] = None
    discordance_assumed: bool = False
    n_discordant: Optional[int] = None
    n_per_group: Optional[float] = None
    reference_difference: Optional[float] = None
    n_for_reference: Optional[int] = None
    direction: Optional[str] = None
    rise: Optional[float] = None
    drop: Optional[float] = None
    shipped_power: Optional[float] = None
    plain_winner_power: Optional[float] = None

    @property
    def has_difference(self) -> bool:
        return bool(np.isfinite(self.difference))

    def summary(self) -> str:
        if self.solved_for == "n":
            return self._required_size()
        return self._reach()

    # ------------------------------------------------------------------
    # min_sample_size
    # ------------------------------------------------------------------

    def _required_size(self) -> str:
        target = (
            f"To detect {_a(_points(self.difference))}-point "
            f"{self._change_word()} at {_rate(self.power)} power and "
            f"{_a(_rate(self.alpha))} significance level"
        )
        if self.paired:
            head = (
                f"{target} you need roughly {self.n:,} paired "
                f"{_plural('comparison', self.n)}."
            )
            return (
                head
                + self._discordant_sentence()
                + self._assumed_sentence()
                + self._small_size_sentence()
                + (
                    f" The baseline pass rate does not enter a paired binary "
                    f"calculation. Two systems can both pass "
                    f"{_rate(self.baseline)} of items and disagree on none of "
                    f"them or on all of them, and it is the disagreement that "
                    f"sets the number above."
                )
                + self._test_sentence()
            )

        head = (
            f"{target} from {_a(_rate(self.baseline))} baseline you need "
            f"roughly {self.n:,} items, {self._groups()}."
        )
        return (
            head
            + self._other_way_size()
            + self._pairing_sentence()
            + self._test_sentence()
        )

    # ------------------------------------------------------------------
    # detectable_effect
    # ------------------------------------------------------------------

    def _reach(self) -> str:
        if self.paired:
            head = f"This eval ran {self.n:,} paired comparisons."
        else:
            head = f"This eval ran {self.n:,} items, {self._groups()}."
        if not self.attainable:
            # The out-of-reach sentence rests on the rate, so a rate that
            # was assumed is said to be one here too.
            return (
                head
                + self._out_of_reach()
                + self._discordant_sentence()
                + self._assumed_out_of_reach()
                + self._test_sentence()
            )
        return (
            head
            + self._smallest_finding()
            + self._discordant_sentence()
            + self._reference_sentence()
            + self._assumed_sentence()
            + (self._floor_sentence() if self.paired else self._pairing_sentence())
            + self._test_sentence()
        )

    def _reference_places(self) -> int:
        """The decimal places, on the points scale, that the reference
        difference and the smallest difference judged the same way print to.

        The reference sentence says how many pairs or items the reference
        difference needs, and the reader sets that against the smallest
        difference this eval could find. Where the two print as one figure
        at one place without being equal, the sentence reads as if the eval
        reached a difference it did not, or missed one it reached. So both
        get the fewest places at which they part. At 930 pairs and a 30%
        rate the smallest difference is 5.03 points, beside 940 pairs
        needed for 5 points. One place everywhere else. audit passes the
        effect at issue as the reference difference, so the effect and the
        smallest difference never print as one figure there either.
        """
        if (self.solved_for != "difference" or self.n_for_reference is None
                or self.reference_difference is None):
            return 1
        # power.py imports this module, so its rule is fetched at call time.
        from .power import _smallest_that_way

        reference = self.reference_difference
        smallest = _smallest_that_way(self, reference)
        if not math.isfinite(smallest) or smallest == reference:
            return 1
        if _points(smallest) != _points(reference):
            return 1
        places = 2
        while (places < _MOST_PARTING_PLACES
               and _points_to(smallest, places)
               == _points_to(reference, places)):
            places += 1
        return places

    def _parted_count(self, x: float) -> str:
        """A smallest difference with its unit, at the places it needs to
        part from the reference difference when it is the one judged
        against it."""
        places = self._reference_places()
        if places > 1:
            # power.py imports this module, so its rule is fetched at call
            # time.
            from .power import _smallest_that_way

            if x != _smallest_that_way(self, self.reference_difference):
                places = 1
        figure = _points_to(x, places)
        return f"{figure} {_plural('point', float(figure))}"

    def _smallest_finding(self) -> str:
        against = (
            "" if self.paired
            else f" against {_a(_rate(self.baseline))} baseline"
        )
        found = self._parted_count(self.difference)
        if self.direction in ("rise", "drop"):
            found = f"a {self.direction} of {found}"
        elif self.direction == "either":
            found += " in either direction"
        head = (
            f" At {_rate(self.power)} power and {_a(_rate(self.alpha))} "
            f"significance level{against} the smallest difference it could "
            f"have found is {found}."
        )
        smaller = (
            f" A smaller difference could still reach significance here, with "
            f"a chance below {_rate(self.power)}"
        )
        if self.paired:
            # Away from the settings the study measured, the shipped test can
            # reach the power below this difference. On 39 pairs at a 30%
            # rate it has 91.0% a hair under the 26.97 points quoted for 90%.
            if self._falls_short_of_the_formula():
                return head + smaller + "."
            return head + smaller + " on the normal approximation."
        # The interval, and at times a plain winner, can reach the power at a
        # smaller difference than the approximation gives.
        return (
            head
            + " That figure is the normal approximation's."
            + smaller + " on that approximation."
            + self._other_way_reach()
        )

    def _other_way_reach(self) -> str:
        """The smallest change the other way, or why there is none.

        Only when the reported difference runs one way. On a baseline of a
        half the two ways give one figure, and the sentence before already
        says so.
        """
        if self.paired or self.direction not in ("rise", "drop"):
            return ""
        other = "drop" if self.direction == "rise" else "rise"
        value = self.drop if other == "drop" else self.rise
        if value is not None and np.isfinite(value):
            return (
                f" The smallest {other} it could have found is "
                f"{self._parted_count(value)}."
            )
        room = self.baseline if other == "drop" else 1.0 - self.baseline
        baseline = _a(_rate(self.baseline))
        power = _rate(self.power)
        if room <= 0:
            # No test reaches the power here, whatever its arithmetic.
            return (
                f" No {other} reaches {power} power here, since {baseline} "
                f"baseline leaves no room for a {other}."
            )
        text = (
            f" On the normal approximation no {other} reaches {power} power "
            f"here, since {baseline} baseline leaves room for a {other} of at "
            f"most {_point_count(room)}."
        )
        chance, reaches = self._plain_limit(other)
        if reaches:
            text += (
                f" Summed over the tables these groups could produce, a plain "
                f"winner still comes up {_rate(chance)} of the time at a "
                f"{other} that large."
            )
        return text

    def _plain_limit(self, way: str) -> tuple:
        """The chance of a plain winner at the largest rise or drop, and
        whether it reaches the power.

        The approximation can put a way out of reach that a plain winner
        reaches. With 21 items in each group, a 30% baseline and the
        defaults, a plain winner comes up 80.2% of the time at a 30-point
        drop. (None, False) where the chance is not worked out, as on an odd
        total.
        """
        # power.py imports this module, so its rule is fetched at call time.
        from .power import _plain_at_the_limit

        return _plain_at_the_limit(
            self.n, self.baseline, way, self.alpha, self.power
        )

    def _change_word(self) -> str:
        """The noun for the difference, which names its way when it has one."""
        if self.direction in ("rise", "drop"):
            return self.direction
        return "difference"

    def _other_way_size(self) -> str:
        """For min_sample_size, how the other way compares with this one.

        Pass rates nearer 50% vary more, so a change toward 50% has less
        power than the same change away from it on the normal approximation.
        Over the tables of a small eval it can be the other way. On 8 items
        in each group, 40 points and a 60% baseline, the interval clears
        zero on 44.7% of samples at a drop and on 40.6% at a rise. So the
        sentence names the approximation. The power there is worked out both
        ways, and the sentence is left out where it does not bear the reason
        out. That takes a power within a point or so of the level. A change
        that would leave the scale has no power at all.
        """
        if self.paired or self.direction not in ("rise", "drop"):
            return ""
        if self.direction == "drop":
            return (
                " A rise that large would put the other pass rate above "
                "100%, so this is the size for a drop."
            )
        if self.baseline - self.difference < 0:
            return (
                " A drop that large would put the other pass rate below 0%."
            )
        if self.n < 2:
            return ""
        # power.py imports this module, so its formula is fetched at call
        # time. A drop from a baseline is a rise from 1 - baseline.
        from .power import _power_independent

        rise, drop = (
            _power_independent(self.n / 2, start, self.difference, self.alpha)
            for start in (self.baseline, 1.0 - self.baseline)
        )
        opening = (
            " On the normal approximation a drop of the same size would have "
        )
        if self.baseline < 0.5 and drop > rise:
            return opening + (
                "more power, since pass rates further from 50% vary less."
            )
        if self.baseline > 0.5 and drop < rise:
            return opening + (
                "less power, since pass rates nearer 50% vary more."
            )
        return ""

    def _out_of_reach(self) -> str:
        null = " A null result from this eval says little about the systems."
        if self.paired and not self.has_difference:
            # The cap on a difference is not the cause here. As in
            # _past_the_cap, the sentence on a null result goes where the
            # shipped test reaches the power at a difference equal to the
            # rate, as on 15 pairs at a rate of 1 and a level of 1e-4.
            if self._one_way_reaches()[1]:
                return self._no_difference()
            return self._no_difference() + null
        if self.paired:
            return self._past_the_cap()
        rise, drop = 1.0 - self.baseline, self.baseline
        if drop <= 0:
            room = f"a rise of at most {_point_count(rise)} and none for a drop"
            short = "that rise does not reach"
        elif rise <= 0:
            room = f"a drop of at most {_point_count(drop)} and none for a rise"
            short = "that drop does not reach"
        else:
            room = (
                f"a rise of at most {_point_count(rise)} and a drop of at "
                f"most {_point_count(drop)}"
            )
            short = "neither reaches"
        text = (
            f" {_a(_rate(self.baseline)).capitalize()} baseline leaves room "
            f"for {room}. On the normal approximation {short} "
            f"{_rate(self.power)} power with this many items, so on that "
            f"approximation no difference of any size reaches it here."
        )
        best = self._plain_out_of_reach()
        if best:
            # As in _past_the_cap, the sentence on a null result would sit
            # badly beside a chance that reaches the power.
            return text + best
        if all(self._plain_limit(way)[0] is None for way in ("rise", "drop")):
            # A plain winner can still reach the power here, as on 27 items
            # at 90% power, where it comes up at least 91.0% of the time at
            # 50 points. The closing sentence says its chance is not worked
            # out, and nothing is said on a null result.
            return text
        return text + (
            f" Summed over the tables these groups could produce, a plain "
            f"winner falls short of {_rate(self.power)} at every difference "
            f"too."
        ) + null

    def _plain_out_of_reach(self) -> str:
        """Where a plain winner reaches the power on an independent eval the
        normal approximation puts out of reach, or an empty string.

        The approximation can fall short where the exact chance does not.
        With 16 items in each group against a 50% baseline and a 5% level it
        puts 95% power out of reach, and a plain winner comes up 96.2% of the
        time at 50 points. A plain winner comes up more often the larger the
        change, so the largest rise and the largest drop are the two to look
        at. The better one is named, and on a baseline of a half they are the
        same.
        """
        if self.paired or self.attainable:
            return ""
        reached = [
            (chance, way) for way in ("rise", "drop")
            for chance, reaches in [self._plain_limit(way)] if reaches
        ]
        if not reached:
            return ""
        chance, way = max(reached)
        room = self.baseline if way == "drop" else 1.0 - self.baseline
        smaller = way
        if self.baseline == 0.5:
            way, smaller = "rise or drop", "change"
        return (
            f" Summed over the tables these groups could produce, a plain "
            f"winner does better than that. It comes up {_rate(chance)} of "
            f"the time at a {way} of {_point_count(room)}, and less often at "
            f"any smaller {smaller}."
        )

    def _past_the_cap(self) -> str:
        """Why a paired figure above the discordance rate is out of reach.

        The figure is the normal approximation's, and no difference can
        exceed the rate. The shipped test has its most power at a difference
        equal to the rate, where every discordant pair falls one way. Where
        that is still short of the power asked for, no difference of any
        size reaches it, on the approximation or on the shipped test. Where
        it is not, as on 220 pairs at a 5% rate and a 1% level, the limit is
        the approximation's alone, and the summary says what the shipped
        test reaches there. Below the rate the shipped test has less power,
        since fewer discordant pairs go one way, and the summary says so in
        place of the sentence that a null result says little. That sentence
        would sit badly beside a power that reaches the target.
        """
        power = _rate(self.power)
        rate = _rate(self.discordance_rate)
        points = _points(self.difference)
        figure = f"{points} {_plural('point', float(points))}"
        most = self._shipped_at_the_rate()
        if most is None:
            # The rate may be a measurement, and audit says the true rate
            # may be higher, so the sentence holds at the rate it was given.
            return (
                f" Reaching {power} power here would take a difference of "
                f"{figure}. A difference can never exceed the discordance "
                f"rate, so at a rate of {rate} no difference of any size "
                f"reaches {power} power. A null result from this eval says "
                f"little about the systems."
            )
        return (
            f" On the normal approximation, reaching {power} power here "
            f"would take a difference of {figure}. A difference can never "
            f"exceed the discordance rate, so on that approximation no "
            f"difference of any size reaches {power} power at a rate of "
            f"{rate}. The test evalaudit runs does better than the "
            f"approximation when nearly every discordant pair goes one way. "
            f"At a difference equal to the rate, where every one does, its "
            f"power is {_rate(most)}. At any smaller difference its power is "
            f"lower."
        )

    def _shipped_at_the_rate(self) -> Optional[float]:
        """The shipped test's power at a difference equal to the rate, where
        it reaches the power the normal approximation puts out of reach.

        That can happen only on a paired result from detectable_effect whose
        figure sits above the rate. None elsewhere, and None where the
        shipped test falls short at the rate too. The summary and audit's
        power finding both read this one rule, so they agree on it.

        A power exactly at the target, such as a half on an odd count at a
        50% rate, can come out a hair below it in floating point. So a power
        that close is settled in exact arithmetic by
        :func:`evalaudit.power._shipped_reaches`, the rule audit's power
        finding uses. A tie reaches the target and any shortfall does not.
        On 29 pairs at a 50% rate and a level of 1e-4 the power is exactly
        a half, and the summary says it reaches a target of a half. At a
        target 5e-10 higher it gives the plain cap.
        """
        if not (self.paired and self.solved_for == "difference"
                and self.has_difference and not self.attainable):
            return None
        most, reaches = self._one_way_reaches()
        return most if reaches else None

    def _one_way_reaches(self) -> tuple:
        """The shipped test's power at a paired difference equal to the
        rate, the most it has at any difference, and whether that reaches
        the power asked for."""
        # power.py imports this module, so its rules are fetched at call
        # time.
        from .power import _one_way_power, _shipped_reaches

        rate = self.discordance_rate
        most = _one_way_power(self.n, rate, self.alpha)
        return most, _shipped_reaches(
            self.n, rate, rate, self.alpha, self.power, most
        )

    def _no_difference(self) -> str:
        """Why a paired eval has no difference in reach at any size.

        Three things leave the difference NaN. With fewer pairs than the
        fewest the shipped test can reject on, no table rejects at any rate.
        At a rate of 1 every pair is discordant, and at a level between
        about 1.2e-7 and 1.6e-6 the test rejects on no table of a few counts
        from 25 up. Otherwise the normal approximation puts nothing in reach
        on this many pairs at any rate, though the shipped test can reject
        on this many. Only the first is said to hold at every rate.
        """
        # power.py imports this module, so its rule is fetched at call time.
        from .power import _fewest_pairs, _rejects_on, _too_few_pairs

        power = _rate(self.power)
        n = f"{self.n:,}"
        if _too_few_pairs(self.n, self.alpha):
            return (
                f" No difference reaches {power} power at this size. That "
                f"holds at every discordance rate, since {n} pairs are too "
                f"few for any difference to reach it."
            )
        if self.discordance_rate == 1.0 and not _rejects_on(self.n, self.alpha):
            return (
                f" No difference reaches {power} power at this size and "
                f"rate. At a rate of 100% all {n} pairs are discordant, and "
                f"at this level the test evalaudit runs rejects on no table "
                f"of {n} discordant pairs."
            )
        # Some count up to n rejects, so this search ends by n.
        fewest = _fewest_pairs(self.alpha)
        return (
            f" No difference reaches {power} power at this size on the "
            f"normal approximation, whatever the discordance rate. With this "
            f"few pairs that approximation is only a rough guide, and the "
            f"test evalaudit runs can reject on as few as {fewest:,} "
            f"discordant pairs at this level."
        )

    # ------------------------------------------------------------------
    # Shared clauses
    # ------------------------------------------------------------------

    def _discordant_sentence(self) -> str:
        if not self.paired or self.n_discordant is None:
            return ""
        n = self.n_discordant
        if n == 0:
            # The count is rounded, so zero means under one pair expected.
            return (
                f" At {_a(_rate(self.discordance_rate))} discordance rate "
                f"that is under one discordant pair on average, and McNemar reads "
                f"only discordant pairs. Items where the two systems agree "
                f"carry no information about which one is better."
            )
        those = "that one" if n == 1 else "those"
        return (
            f" At {_a(_rate(self.discordance_rate))} discordance rate that "
            f"is about {n:,} discordant {_plural('pair', n)}, and McNemar reads "
            f"only {those}. The rest of the items agree across both systems "
            f"and carry no information about which one is better."
        )

    def _reference_sentence(self) -> str:
        if self.n_for_reference is None or self.reference_difference is None:
            return ""
        unit = "comparisons" if self.paired else "items"
        word = "difference"
        if not self.paired:
            # Priced the way min_sample_size prices it, a rise when one fits.
            way = _independent_way(self.baseline, self.reference_difference)
            if way in ("rise", "drop"):
                word = way
        places = self._reference_places()
        figure = _points_to(self.reference_difference, places)
        return (
            f" To find {_a(figure)}-point "
            f"{word} you would have needed roughly "
            f"{self.n_for_reference:,} {unit}, and this eval ran {self.n:,}."
        )

    def _assumed_sentence(self) -> str:
        """The assumed rate, for a summary with a difference in reach.

        It says which way the rate moves the size only where the size never
        falls as the rate rises, the lowest rate the difference allows needs
        fewer pairs, and a rate of 100% needs more. That is
        :meth:`_rate_moves_the_size`. Elsewhere it says the figures depend
        on the rate.
        """
        if not self.discordance_assumed:
            return ""
        why = "the figures here depend on it"
        if self._rate_moves_the_size():
            why = "a lower rate needs fewer pairs and a higher one needs more"
        return self._assumed_opening() + (
            f" Supply the rate your own eval produced, since {why}."
        )

    def _sized(self) -> tuple:
        """The difference the summary sizes, and the pairs or items it
        needs. Either can be None."""
        if self.solved_for == "n":
            return self.difference, self.n
        return self.reference_difference, self.n_for_reference

    def _rate_moves_the_size(self) -> bool:
        """Whether a lower rate needs fewer pairs for the difference the
        summary sizes, and a higher rate more.

        A paired size at a rate pi and a difference d is
        [z sqrt(pi) + z_beta sqrt(pi - d^2)]^2 / d^2, rounded up, and never
        under the fewest pairs from which the shipped test always rejects.
        The rate has to hold the difference, so pi runs from d up, and d
        must be below the rate for a lower one to exist. At a power of a half
        or more z_beta is not negative, and both terms grow with pi. Below a
        half the bracket grows with pi from z^2 d^2 / (z^2 - z_beta^2) up,
        and that is at most d when 1 - z_beta^2 / z^2 is at least d. Where
        either holds the size never falls as the rate rises, so the fewest
        pairs any rate needs are the ones at a rate of d.

        Rounding up can hold the size still over the whole range below. 29
        points at 10% power and a 5% level need 6 pairs, the fewest, at
        every rate from 29% to 40%. 29.9 points at the defaults need 24 at
        every rate from 29.9% to 30%. So this also asks that a rate of d
        need fewer pairs than the size quoted and a rate of 100% more.
        """
        difference, size = self._sized()
        if not self.paired or difference is None or size is None:
            return False
        if not difference < self.discordance_rate:
            return False
        # power.py imports this module, so its rules are fetched at call time.
        from .power import _critical_values, _paired_size, _steady_pairs

        z, z_beta = _critical_values(self.alpha, self.power)
        if not (z_beta >= 0 or 1.0 - z_beta**2 / z**2 >= difference):
            return False
        floor = _steady_pairs(self.alpha)

        def pairs_at(rate: float) -> int:
            raw = _paired_size(rate, difference, self.alpha, self.power)
            return max(int(np.ceil(raw)), floor)

        return bool(pairs_at(difference) < size < pairs_at(1.0))

    def _assumed_out_of_reach(self) -> str:
        """The assumed rate, for a paired eval with nothing in reach.

        Here a lower rate moves the verdict the other way. The difference
        that reaches the power grows with the square root of the rate, and
        the cap on a difference is the rate itself, so a lower rate leaves
        the eval out of reach and only a higher one can bring a difference
        in reach. When no difference of any size reaches the power, the
        cause is the number of pairs alone. The sentence before already says
        no rate changes it, so only the opening is added. Where the shipped
        test reaches the power at a difference equal to the rate, the eval
        is out of reach on the approximation alone, and the sentence says
        so.
        """
        if not self.discordance_assumed:
            return ""
        if not self.has_difference:
            return self._assumed_opening()
        lower = "A lower"
        if self._shipped_at_the_rate() is not None:
            lower = "On the approximation a lower"
        return self._assumed_opening() + (
            f" {lower} rate would leave this eval out of reach too, and only "
            f"a higher one could bring a difference in reach. Supply the rate "
            f"your own eval produced."
        )

    def _assumed_opening(self) -> str:
        """Where the rate came from, and whether it errs on the safe side.

        Real evals usually run below 30%, and on the normal approximation a
        lower rate gives a difference and a size no larger, so the
        stand-in is called conservative. Not in three cases. Where the
        difference the summary sizes is at or above the rate, a real
        difference that size needs a rate at least that large, so 30% is
        the lowest it allows. Where the summary gives the shipped test's
        power at a difference equal to the rate, fewer pairs are discordant
        at a lower true rate, and that figure does not err on the safe side.
        Where ``shipped_power`` is set, audit prints the shipped test's power
        at the effect at a rate of exactly 30%. A lower true rate can give
        that test less power. On 13 pairs at a 25% level it has 55.2% at
        29.1 points at a rate of 30%, and 55.1% at 29.1%. So the stand-in is
        not called conservative there either.
        """
        opening = (
            f" The discordance rate was not supplied, so "
            f"{_rate(self.discordance_rate)} was assumed."
        )
        difference, _ = self._sized()
        if (
            (difference is not None and difference >= self.discordance_rate)
            or self.shipped_power is not None
            or self._shipped_at_the_rate() is not None
        ):
            return opening + " It is not a measurement."
        return opening + (
            " That is a conservative stand-in and it is not a measurement."
        )

    def _falls_short_of_the_formula(self) -> bool:
        """Whether this paired result sits where the study found the shipped
        test short of the formula at every setting it looked at."""
        rate = self.discordance_rate
        return (
            self.power == 0.8 and self.alpha == 0.05
            and _MEASURED_PAIRS[0] <= self.n <= _MEASURED_PAIRS[1]
            and rate is not None
            and _MEASURED_RATES[0] <= rate <= _MEASURED_RATES[1]
        )

    def _floor_sentence(self) -> str:
        """How the normal approximation sits against the shipped test.

        examples/mcnemar_power_study.py works out the exact power of the
        shipped test. At 80% power and a 5% level, from 12 to 2,000 pairs
        and at rates from 2% to 90%, it fell short of the formula at every
        setting looked at, so only there is the difference called a floor.
        Elsewhere the shipped test can land above or below the power asked
        for, and with fewer than about a dozen discordant pairs it can be
        far off either way. So no other sentence gives the gap a direction.
        """
        opening = " This is the standard normal approximation for McNemar"
        discordant = self.n if self.n_discordant is None else self.n_discordant
        if self._falls_short_of_the_formula():
            return opening + (
                ", and it runs a little ahead of the continuity-corrected and "
                "exact forms evalaudit actually uses. Read the number as a "
                "floor on what the eval could have found. The true reach is "
                "slightly worse."
            )
        if discordant < _FEW_PAIRS:
            return opening + (
                f". With this few discordant pairs the test evalaudit runs "
                f"moves in coarse steps, so its power at that difference can "
                f"be far from {_rate(self.power)}, above or below. Read the "
                f"number as a rough guide."
            )
        return opening + (
            f". The continuity-corrected and exact forms evalaudit actually "
            f"uses can have more or less than {_rate(self.power)} power at "
            f"that difference, so the true reach can be better or worse than "
            f"this."
        )

    def _small_size_sentence(self) -> str:
        """For min_sample_size, how a paired size sits against the shipped
        test.

        The size is the normal approximation's. The shipped test has 0.784
        on the 940 pairs given for 5 points at 80% power and a 30% rate, and
        0.937 on the 50 given for 19.7 points at 90% power and a 20% rate.
        So the summary asks for room above the size, as audit's power
        finding does. Under a dozen pairs the size can be well off. At 6
        pairs the shipped test has 0.531 for a 90-point difference at a 90%
        rate, and 0.997 for a 99.9-point difference at a rate of 1, so the
        caution there gives no direction.
        """
        if self.n >= _FEW_PAIRS:
            return (
                f" This size comes from the normal approximation. The test "
                f"evalaudit runs can have more or less than "
                f"{_rate(self.power)} power with this many pairs, so leave "
                f"room above that size."
            )
        return (
            f" With this few pairs the normal approximation behind this size "
            f"can be well off. At this size the power of the test evalaudit "
            f"runs can be far from {_rate(self.power)}, above or below."
        )

    def _pairing_sentence(self) -> str:
        return (
            " Running both systems on the same items would cut this sharply. "
            "Pairing removes the item-to-item difficulty that an independent "
            "comparison has to absorb, and most evals can pair."
        )

    def _groups(self) -> str:
        """How the items split between two groups, in whole items.

        The arithmetic runs at n / 2 per group, which is a half item on an
        odd total. A count of items is never printed as a fraction, so an
        odd total is reported as the nearest split.
        """
        smaller = self.n // 2
        larger = self.n - smaller
        if smaller == larger:
            return f"{smaller:,} in each group"
        return f"{smaller:,} in one group and {larger:,} in the other"

    def _test_sentence(self) -> str:
        """Which test the power is for, and how the verdict relates to it.

        On an independent design the score interval clears zero exactly
        when the pooled z test rejects, and a plain winner also needs
        Fisher's exact test. So the figures are the interval's, worked out on
        the test's normal approximation. Where ``plain_winner_power`` is set
        the summary gives the chance of a plain winner. On an odd total or a
        very large one it says that chance is not worked out, and it does not
        compare it with the figures. The approximation can fall short of it,
        as on 10,001 items in each group against a 0% baseline at 90% power,
        where a plain winner comes up 95.0% of the time at the smallest
        difference. Where a plain winner falls short at every difference it
        says a plain winner has somewhat less power, and where one reaches a
        power the approximation puts out of reach it says neither.
        """
        if self.paired:
            return (
                " The power is for McNemar's test. compare_paired and audit "
                "read their verdict from Tango's score interval, a related "
                "procedure. Near the boundary the two can disagree, so power "
                "for one is not a promise for the other."
            )
        text = (
            f" The power is for the pooled two-proportion z test, on its "
            f"normal approximation, and the test can reject more or less "
            f"often than that approximation says. On 0/1 scores "
            f"compare_independent builds its score interval from the same "
            f"statistic, and at {_rate(1.0 - self.alpha)} confidence that "
            f"interval clears zero exactly when the test rejects. It names a "
            f"plain winner only when Fisher's exact test rejects as well, "
            f"which happens less often."
        )
        if self._plain_out_of_reach():
            return text
        # power.py imports this module, so its limit is fetched at call time.
        from .power import _PLAIN_GROUPS

        not_worked_out = (
            " So these figures are the interval's. The chance of a plain "
            "winner is not worked out "
        )
        if self.n % 2:
            return text + not_worked_out + (
                "here, since an odd total does not split into equal groups."
            )
        if self.n // 2 > _PLAIN_GROUPS:
            return text + not_worked_out + (
                f"above {_PLAIN_GROUPS:,} items in each group."
            )
        if self.plain_winner_power is None:
            return text + (
                " So these figures are the interval's, and a plain winner has "
                "somewhat less power."
            )
        if self.solved_for == "n":
            where = (
                "Summed over the tables groups of this size could produce, a "
                "plain winner at that difference"
            )
        else:
            where = (
                "Summed over the tables these groups could produce, a plain "
                "winner at the smallest difference above"
            )
        return text + (
            f" {where} comes up {_rate(self.plain_winner_power)} of the time."
        )

    def __str__(self) -> str:  # pragma: no cover
        return self.summary()


# --------------------------------------------------------------------------
# audit
# --------------------------------------------------------------------------

# The three words a finding can carry, in the order a report is read. They
# are not degrees of one thing. Critical means this data cannot support the
# conclusion as stated, warning means nothing found leaves it unsupported and
# something weakens it, and info is context.
_SEVERITIES = ("critical", "warning", "info")

# The line for judge-human agreement. It is the same number as _ALPHA_FLOOR
# and it is not the same kind of number. See AuditConfig.
_JUDGE_THRESHOLD = _ALPHA_FLOOR

# The titles of the compare findings the report summary has to find. The
# summary finds each by its title, so each lives here once.
#
# The not-checked warning is for claim text with no claimed_winner. The next
# two are the claimed-winner states the interval settles, one each way. The
# untestable title is for a margin with no interval, and the borderline ones
# are for an interval and a test that disagree about zero. With
# a claimed winner the borderline title says which way the margin points.
_DIRECTION_NOT_CHECKED = "The claimed direction was not checked"
_CONTRADICTS_CLAIMED_WINNER = (
    "The headline margin contradicts the claimed winner"
)
_SUPPORTS_CLAIMED_WINNER = "The headline margin supports the claimed winner"
_MARGIN_UNTESTABLE = "The headline margin cannot be tested on this data"
_MARGIN_BORDERLINE = "The headline margin is borderline"
_BORDERLINE_TOWARD = (
    "The headline margin is borderline and points toward the claimed winner"
)
_BORDERLINE_AWAY = (
    "The headline margin is borderline and points away from the claimed "
    "winner"
)
# Which way each borderline title points, as the summary words it.
_BORDERLINE_SIDES = {
    _MARGIN_BORDERLINE: "",
    _BORDERLINE_TOWARD: "toward",
    _BORDERLINE_AWAY: "away from",
}

# The judge finding on a judge that clears its line while slices of fewer
# than 30 items sit below its interval. It is a warning, and the report
# summary reads the pass on the line it carries as it reads any other pass.
_THIN_SLICE_OPENING = "The judge may come apart on "


def _thin_slice_title(count: int) -> str:
    """The title of that finding for ``count`` thin slices."""
    slices = "a thin slice" if count == 1 else f"{count} thin slices"
    return f"{_THIN_SLICE_OPENING}{slices} of the data"


@dataclass(frozen=True, eq=False)
class AuditConfig(_Result):
    """What the audit is being asked to check, and what it may assume.

    Everything here has a default that suits a two-system pass-rate eval, so
    a first run needs none of it. The three worth setting are ``claim``,
    which puts the sentence being audited at the top of the report,
    ``effect_of_interest``, which is the difference the decision actually
    turns on, and ``claims_direction``, which says whether anyone is
    asserting that one system beat the other. A margin whose interval
    crosses zero is critical when a direction is being claimed and a warning
    when it is not, because in the second case nobody is leaning on it.

    ``claimed_winner`` names the score system the claim says is better, and
    scores are read with higher as better. It needs exactly two score
    systems and ``claims_direction=True``. Names are matched as text, so 1
    and "1" name the same system. For a metric where lower is better, pass 1
    minus each 0/1 score, or the negated score for a continuous metric. 1
    minus a 0/1 score is still 0/1, so the pass-rate intervals, the
    comparison and the power check still run on it.

    The margin finding then lands in one of four states. The interval
    excludes zero on the claimed winner's side, and the title says the
    headline margin supports the claimed winner. That is info. The interval
    excludes zero on the other side, and the title says the headline margin
    contradicts the claimed winner. That is critical. The evidence is
    insufficient when the interval includes zero or when the margin is
    borderline, and both are critical. Borderline means the interval and
    the method's own test disagree about zero, so a borderline margin never
    supports or contradicts anything. Its title says whether it points
    toward or away from the claimed winner. Last, the claim cannot be
    evaluated when the data gives the margin no interval at all, and the
    title says the headline margin cannot be tested on this data. That is
    critical.

    A borderline margin is one whose interval and the method's own test
    disagree about zero. It follows the same split as one whose interval
    includes zero. It is critical when ``claims_direction`` is
    True, since the claimed direction is not settled by every procedure the
    report shows, and a warning when it is False.

    Any ``claim`` text with ``claims_direction=True`` and no
    ``claimed_winner`` gets a warning that its direction was not checked
    when the margin excludes zero. The text is displayed and never parsed,
    so the warning fires whatever the text says. A claim of nothing but
    spaces is no claim.

    ``paired`` is left as None so the design is read off the data. Two
    systems scored on the same number of items are taken as paired, which is
    how most evals are built. The margin and power findings then say the
    pairing was inferred from equal length, that equal length does not show
    the items match, and how to override it, and
    ``AuditReport.pairing_inferred`` is True, and the report summary says so
    in one sentence. Set ``paired=False`` when item i of one system is not
    item i of the other, and ``paired=True`` to confirm the pairing. Unequal
    lengths are read as independent. A paired comparison pairs items by
    position and does not align two pandas Series on their index. So when
    the comparison would be paired, two Series whose indexes hold a shared
    label at different positions are refused, since position would pair
    different items with each other.

    ``discordance_rate`` is for paired binary designs only. When both score
    sets are 0/1 the rate is measured from the data and this is ignored,
    since a measured rate always beats a supplied one.

    ``n_boot`` sizes the agreement and judge bootstraps, the two that
    resample. The score and comparison intervals keep their own module
    defaults, which are higher because those resamples are cheap. 0 means no
    interval on alpha. Any other value has to put at least one resample in
    each tail of the interval, so it must be at least 2 / (1 - confidence),
    rounded up. That is 40 at 95%, 20 at 90% and 2000 at 99.9%. A smaller
    count is refused before anything runs, since each bound would be the
    most extreme resample drawn. The modules still accept it and say so in
    their summaries. The default of 1000 is below that floor above 99.8%
    confidence, so set ``n_boot`` there.

    ``level`` is the measurement level of the rater ratings. ``judge_level``
    is the level of the judge and human labels, and None means the same as
    ``level``. Set them apart when the ratings are numeric grades and the
    judge labels are words, for example ``level="ordinal"`` and
    ``judge_level="nominal"``.

    ``seed`` fixes every resampled interval in the report. Left as None,
    those intervals can move slightly between runs, and the report summary
    says so when one was computed.

    Every field is checked before any check runs, whatever the data.
    ``power`` must exceed ``alpha``, rates and the effect sit in (0, 1],
    thresholds are finite and at most 1, and the levels must be ones the
    modules know. ``claim`` is None or a string, ``claims_direction`` is
    True or False, ``paired`` is None, True or False, and ``n_boot`` is 0
    or a whole number no smaller than the floor for the tails.
    ``confidence`` and ``seed`` go through the same checks as in every
    module, so a refusal reads the same and a numpy integer seed prints as
    the number it holds. ``confidence``, ``power`` and ``alpha`` are read
    the way every module reads a level, and the returned report's config
    holds the plain float read. A float32 or float16 is the decimal its
    own type prints, so ``np.float32(0.05)`` is 0.05, and beside a
    confidence of 0.95 the report reads the two as one level. A Decimal, a
    Fraction or a float64 is the nearest float. ``agreement_threshold``,
    ``judge_threshold``, ``effect_of_interest`` and ``discordance_rate`` are
    read the same way, so ``np.float32(0.667)`` is the 0.667 line and
    ``Decimal("0.7")`` is 0.7. ``seed`` is None or a
    non-negative whole number. A bool is refused as a seed. The modules also
    take a numpy Generator, BitGenerator or SeedSequence, and the audit
    refuses all three. The report keeps its seed in its config, and a whole
    number there can be passed back in to run the same report again.

    Thresholds
    ----------
    The two default to the same number and they earned it differently, so
    they are separate settings and should be set separately.

    The interval on alpha decides, the way the interval on the margin does.
    An interval wholly above the threshold passes. One wholly below it is a
    warning that agreement falls below it. An interval that touches or
    crosses the threshold is a warning that the data cannot show agreement
    clears it. Touching the line is not clearing it. An interval with no
    width at or above the threshold, such as 1.000 to 1.000 on items that
    all agree, measures no sampling error. For items with no disagreement
    at all at the nominal level, the audit reads a lower bound on alpha in
    its place, built from the exact one-sided Clopper-Pearson upper bound
    on the share of items that disagree. A bound above the threshold
    passes. The bound assumes the items with a disagreement carry no more
    ratings than the most any item in the data carries, which a design
    that sends only contested items to extra raters breaks. When the bound
    falls short, and always at the ordinal and interval levels, where the
    scale's range is unknown, the finding is a warning that could not give
    an answer. With an interval of 1.000 to 1.000 it gives the exact
    Clopper-Pearson upper bound on the share of items with any
    disagreement. With too many undefined resamples for an interval it
    says the data cannot show agreement clears the threshold. The
    ``audit`` docstring gives the bound and the known cases where one
    disagreement reads stronger than none, or one extra rating reads
    weaker. A value that no resample can move and that sits below the
    threshold reads as below it, and the finding gives the exact upper
    bound on the share of items that agree. The module summaries carried
    in each finding keep the conventional 0.667 and 0.800 lines. When a
    threshold here differs from 0.667, the finding names it and says where
    it sits against those lines, and a pass the conventional floor would not
    give is named in the report summary. At the default threshold, a pass
    whose interval does not sit wholly above 0.800 is titled as clearing the
    floor for tentative conclusions.

    With slices, the slice the judge result names is held to
    ``judge_threshold`` too. It is a critical finding unless its own
    interval sits wholly above that line, and the finding says where the
    whole eval sits against the line. A named slice that clears the line
    trails the rest without falling short of it, and the judge finding is
    the pass the whole eval gives, read on the lower of the two intervals.

    ``agreement_threshold`` is 0.667, the lower of Krippendorff's two
    conventional decision lines for drawing conclusions from coded data. By
    that convention, above 0.800 is treated as reliable, 0.667 to 0.800
    supports tentative conclusions, and below 0.667 supports none.
    ``rater_agreement`` already reads its verdict off those same lines, so
    the audit is repeating the module rather than inventing a rule. They
    are conventions and not properties of the data. What a wrong grade costs
    downstream, how many items were graded twice, how raters were assigned,
    missing ratings, how often each category is used, the width of the
    interval and the choice of chance correction all bear on where a study
    should draw its line. An undefined alpha clears no line.

    ``judge_threshold`` is 0.667 because it was borrowed from there. It is a
    convention imported from content analysis, where it describes when two
    humans coding text agree well enough to pool their work. Nobody has
    validated it as the point where an LLM judge becomes safe to rank
    systems with, and this library is not claiming they have. Set it from
    what the decision can tolerate. A judge picking which of two models
    ships needs to track humans far more closely than one triaging a queue
    for human review, and neither number is 0.667 for any reason beyond
    habit.
    """

    claim: Optional[str] = None
    claims_direction: bool = True
    effect_of_interest: Optional[float] = None
    confidence: float = 0.95
    level: str = "nominal"
    agreement_threshold: float = _ALPHA_FLOOR
    judge_threshold: float = _JUDGE_THRESHOLD
    power: float = 0.8
    alpha: float = 0.05
    paired: Optional[bool] = None
    discordance_rate: Optional[float] = None
    n_boot: int = 1000
    seed: Optional[int] = None
    claimed_winner: Optional[str] = None
    judge_level: Optional[str] = None


@dataclass(frozen=True, eq=False)
class Finding(_Result):
    """One thing the audit found, and what it means for the claim.

    ``severity`` is one of the three words in ``_SEVERITIES``. ``check``
    names the check that produced this, which is what the report sorts on
    inside a severity. ``result`` is the object the underlying module
    returned, kept so a reader can go back to the numbers, and ``detail``
    carries that object's own ``summary()`` word for word, framed by a line
    on what it means for the claim and a line on what to do about it.

    On a margin the summary calls the first system System A and the second
    System B. When the summary names a letter, ``detail`` says once which
    name each letter stands for. When that key could be misread, it prints
    the names where the summary has its letters instead, and gives no key.
    That is when the first name holds the letter B as a word of its own, or
    the second holds A, as in "model-b" or "B2" first or "arm A" second. A
    letter is a word of its own when no other letter touches it, so a digit
    or a mark may. It is also when either name holds "System A" or "System
    B" in any case, with anything after it, as in "System Bravo", "system_b
    v2" or "SYSTEM-ALPHA". With no gap after "System" the letter must not
    run into a word, so "SystemB" counts and "systematic" does not. A
    capital after a lower-case "system" starts a word, so "SystemBravo"
    counts too. Each name is read as given and again after NFKC
    normalisation and case folding, so a name in fullwidth, circled or
    bold mathematical letters counts as the same name in plain letters
    would. Names that are exactly "System A" and "System B", in that order,
    print as the summary does.

    ``answered`` is False when the check had data and could not give an
    answer. The data was too thin for an interval, a statistic came out
    undefined, a fit could not be made, or no item was graded twice so there
    was no agreement to measure. Such a finding is always a
    warning or worse, and ``result`` is None when the module refused the
    data, with the module's reason carried in ``detail``.

    ``decided_by`` says which part of a result the severity was read from,
    when the result carries more than one. The length check sets it to
    ``"preference_fit"`` or ``"disagreement_fit"``, and to None when no fit
    decided the finding. That is when neither fit could be made, or when
    the judge matched the humans on every pair so the check on the judge's
    own length association could not be made. It is None elsewhere.

    ``lower_bound`` is set on an agreement or judge finding at the nominal
    level when no item carries any disagreement and an interval was asked
    for. Resampling such a record measures no sampling error, so the audit
    reads a lower bound on alpha in its place. It comes from the exact
    one-sided Clopper-Pearson upper bound on the share of items that
    disagree, with every rating on each such item a different label. It
    assumes those items carry no more ratings than the most any item in
    the data carries. The finding passes when this bound clears the
    threshold, and the report summary reads it in place of the interval.
    It is None elsewhere, which
    includes every finding at the ordinal and interval levels.
    """

    check: str
    severity: str
    title: str
    detail: str
    result: object = None
    answered: bool = True
    decided_by: Optional[str] = None
    lower_bound: Optional[float] = None

    def summary(self) -> str:
        return f"[{self.severity}] {self.title}. {self.detail}"

    def __str__(self) -> str:  # pragma: no cover
        return self.summary()


@dataclass(frozen=True, eq=False)
class SkippedCheck(_Result):
    """A check that could not run, and the data that would have let it.

    Silence about a check reads as a pass. Every check the audit knows how
    to run either produces a finding or turns up here saying what was
    missing, so a thin report is visibly thin.

    ``had_data`` is False when the data the check needs was not supplied.
    It is True when the data was there and the check could not use it, such
    as power on scores that are not 0/1, or a comparison among three
    systems. The report counts the two kinds apart, and a check with data it
    could not use keeps the report from reading clean.
    """

    check: str
    title: str
    reason: str
    had_data: bool = False

    def summary(self) -> str:
        return f"{self.title}: {self.reason}"

    def __str__(self) -> str:  # pragma: no cover
        return self.summary()


def _resampled(result) -> bool:
    """Whether a result in a finding carries an interval from resampling.

    The bootstrap intervals on scores and margins, and the item bootstraps
    on alpha. The Wilson, t and Clopper-Pearson intervals, the Tango and
    Mee score intervals, the Hodges-Lehmann interval, the profile
    likelihood fits in length_bias and the power arithmetic draw nothing,
    so the seed does not touch them.
    """
    if isinstance(result, (ScoreCI, ComparisonResult)):
        return result.method == "bootstrap" and result.has_interval
    if isinstance(result, (AgreementResult, JudgeValidation)):
        return result.n_boot > 0 and result.has_interval
    return False


def _passes_its_line(finding) -> bool:
    """Whether an agreement or judge finding is a pass on its line.

    Every info finding of the two checks is one. So is the judge warning on
    thin slices, which the audit gives only when the judge clears its line.
    A warning that the data cannot show the line is cleared, or that the
    interval sits below it, is never one.
    """
    return finding.severity == "info" or (
        finding.check == "judge"
        and finding.title.startswith(_THIN_SLICE_OPENING)
    )


def _pass_low(finding) -> Optional[float]:
    """The lowest figure a pass rests on, or None.

    The finding's ``lower_bound`` when it passed on that bound, and the
    lower end of its interval otherwise. A judge pass beside slices that
    ``slice_is_distinguishable`` counts rests on each of their intervals
    too, so the lowest of all those lower ends is read.
    """
    result = finding.result
    low = finding.lower_bound
    if low is None:
        low = getattr(result, "ci_low", None)
    if (
        low is not None
        and isinstance(result, JudgeValidation)
        and "ci_low" in result.by_slice.columns
    ):
        rows = result._slice_rows()
        lows = result.by_slice["ci_low"].to_numpy(
            dtype=float, na_value=np.nan
        )[rows.below & rows.enough]
        lows = lows[np.isfinite(lows)]
        if lows.size:
            low = min(low, float(lows.min()))
    return low


@dataclass(frozen=True, eq=False)
class AuditReport(_Result):
    """Everything the audit found, ranked by what changes the decision.

    ``findings`` is sorted by severity first, so the report opens with what
    leaves the conclusion unsupported, and by check order inside a severity. A reader
    who stops after the first entry has read the most important one.

    ``not_run`` is the other half of the report. A check with no data behind
    it is listed there with the reason, never left out.

    A report of nothing but info is a result, not an empty file. It says the
    checks that ran did not find a problem in what they could test. That
    does not show the eval is sound. It still carries every number, because
    those numbers are what makes it worth sending.

    A check that had data and could not give an answer never lets the
    report read clean. Its finding is a warning or worse with ``answered``
    False, or it sits in ``not_run`` with ``had_data`` True. ``unanswered``
    lists those checks, and the summary counts them apart from the checks
    that had no data at all.

    ``pairing_inferred`` is True when the two score systems were read as
    paired because they have the same number of items and the config left
    ``paired`` as None. The summary then says so in one sentence.

    The summary never says that no problem leaves the conclusion
    unsupported while the headline margin is borderline. Nor does it say so
    when an agreement or judge warning has its whole interval below the
    conventional 0.667 floor. It then says the scores from those raters or
    that judge do not support firm conclusions, beside a borderline margin
    and beside a claim whose direction was not checked too. Nor does it say
    so when no check in the report gave an answer. It says the report has
    not tested the conclusion. A pass on a threshold set below 0.667 keeps
    that sentence, even with its whole interval below the floor, and the
    summary then names the threshold and the floor. The judge warning on
    thin slices is given only when the judge clears its line, so the summary
    names the threshold and the floor there too. It is still a warning, so
    with its whole interval below the floor it does not keep that sentence.
    A judge pass beside slices of 30 items or more below the overall
    interval rests on the interval of each of them as well. A warning that
    the data cannot show the line is cleared, or that sits below it, is
    never named as a pass. When no seed was set and some
    interval in the report came from resampling, it says once that those
    intervals can move slightly between runs.
    """

    findings: tuple
    not_run: tuple
    config: AuditConfig
    pairing_inferred: bool = False

    @property
    def unanswered(self) -> tuple:
        """The checks that had data and could not give an answer.

        Each check is named once, findings first in report order, then the
        checks in ``not_run`` that had data they could not use.
        """
        names = [f.check for f in self.findings if not f.answered]
        names += [s.check for s in self.not_run if s.had_data]
        return tuple(dict.fromkeys(names))

    @property
    def severity_counts(self) -> dict:
        """How many findings of each severity, zeros included.

        The zeros are the point. A report with no criticals says so rather
        than leaving the reader to count.
        """
        counts = {severity: 0 for severity in _SEVERITIES}
        for finding in self.findings:
            counts[finding.severity] += 1
        return counts

    @property
    def worst_severity(self) -> Optional[str]:
        """The severity of the top finding, or None on an empty report."""
        if not self.findings:
            return None
        return self.findings[0].severity

    def summary(self) -> str:
        counts = self.severity_counts
        parts = []
        claim = (self.config.claim or "").rstrip()
        if claim:
            # A claim that already ends a sentence keeps its own mark.
            stop = "" if claim[-1] in ".?!" else "."
            parts.append(f"Claim under audit: {claim}{stop}")
        parts.append(self._verdict(counts))
        parts.append(self._pairing_sentence())
        parts.append(self._convention_sentence())
        parts.append(self._seed_sentence())
        parts.append(self._coverage())
        return " ".join(part for part in parts if part)

    def _pairing_sentence(self) -> str:
        """The inferred pairing, named where a reader of the summary alone
        sees it, since equal length does not show that the items match.
        The margin finding carries how to change it."""
        if not self.pairing_inferred:
            return ""
        return (
            "The pairing of the two systems was inferred from equal length, "
            "and the margin finding says how to confirm or override it."
        )

    def _convention_sentence(self) -> str:
        """A pass that only a line below the conventional floor gives.

        The pass is read on the interval's lower end, or on the finding's
        ``lower_bound`` when it passed on that bound. A judge pass beside
        slices that ``slice_is_distinguishable`` counts rests on each of
        their intervals too, and the lowest of all those lower ends is read.
        The judge warning on a thin
        slice is a pass on the line and is read the same way. A warning
        that the data cannot show the line is cleared, or that sits below
        it, is never named here. The finding says this in its detail, since
        the module summaries keep the conventional lines while the audit
        follows the configured one. A report whose summary reads clean has
        to say it too, since the module summary in that detail tells the
        reader to fix the rubric.
        """
        passes = []
        for check, threshold, name in (
            ("agreement", self.config.agreement_threshold, "Rater agreement"),
            ("judge", self.config.judge_threshold, "The judge"),
        ):
            if not threshold < _ALPHA_FLOOR:
                continue
            for finding in self.findings:
                if finding.check != check or not _passes_its_line(finding):
                    continue
                low = _pass_low(finding)
                if low is not None and not low > _ALPHA_FLOOR:
                    passes.append((name, threshold))
                    break
        floor = _line_as_given(_ALPHA_FLOOR)
        if len(passes) == 1:
            name, threshold = passes[0]
            return (
                f"{name} passes only against the {_line_as_given(threshold)} "
                f"line this report set, below the conventional floor of "
                f"{floor}."
            )
        if passes:
            return (
                f"Rater agreement and the judge pass only against lines this "
                f"report set below the conventional floor of {floor}."
            )
        return ""

    def _seed_sentence(self) -> str:
        """Say once that an unseeded report can move between runs."""
        if self.config.seed is not None:
            return ""
        if not any(_resampled(finding.result) for finding in self.findings):
            return ""
        return (
            "No seed was set, so the resampled intervals can move slightly "
            "between runs. Pass seed in the config for a fixed report."
        )

    def _below_floor_sentence(self) -> str:
        """Agreement that sits wholly below the conventional floor.

        A rater or judge warning whose whole interval is below 0.667 says
        the scores from those raters or that judge are too noisy to build
        on. An interval of no width counts when its ends are below it. With
        no interval the estimate stands in only when every item carries the
        same labels and the finding gave an answer, since no resample can
        move that value. An estimate with no interval because none was asked
        for, or because too many resamples were undefined, could sit either
        side of the floor, so it never reads as wholly below it. The
        verdict then says the scores do not support firm conclusions, in
        place of saying no problem leaves the conclusion unsupported. Empty
        when neither check is below the floor.
        """
        below = set()
        for finding in self.findings:
            if finding.severity != "warning":
                continue
            result = finding.result
            estimate = {"agreement": "alpha", "judge": "agreement"}.get(
                finding.check
            )
            if estimate is None or not hasattr(result, "ci_high"):
                continue
            top = result.ci_high
            if not np.isfinite(top):
                fixed = finding.answered and getattr(
                    result, "identical_items", False
                )
                if not fixed:
                    continue
                top = getattr(result, estimate)
            if np.isfinite(top) and top < _ALPHA_FLOOR:
                below.add(finding.check)
        floor = _agree(_ALPHA_FLOOR, (_ALPHA_FLOOR, _ALPHA_RELIABLE))
        if below == {"agreement", "judge"}:
            return (
                f"Rater agreement and the judge's agreement with the humans "
                f"both sit wholly below the conventional floor of {floor}, so "
                f"the scores from these raters and this judge do not support "
                f"firm conclusions."
            )
        if below == {"agreement"}:
            return (
                f"Rater agreement sits wholly below the conventional floor of "
                f"{floor}, so the scores from these raters do not support firm "
                f"conclusions."
            )
        if below == {"judge"}:
            return (
                f"The judge's agreement with the humans sits wholly below the "
                f"conventional floor of {floor}, so the scores from this judge "
                f"do not support firm conclusions."
            )
        return ""

    def _verdict(self, counts: dict) -> str:
        criticals = counts["critical"]
        warnings = counts["warning"]
        if criticals:
            verdict = (
                f"{criticals} critical {_plural('finding', criticals)}, "
                f"{warnings} {_plural('warning', warnings)} and "
                f"{counts['info']} for context. On the critical "
                f"{_plural('finding', criticals)} this data cannot support "
                f"the conclusion as stated."
            )
            if self._margin_is(_CONTRADICTS_CLAIMED_WINNER):
                verdict += (
                    f" The interval on the margin shows "
                    f"{self.config.claimed_winner} behind, against the claim."
                )
            else:
                verdict += " That does not mean the conclusion is wrong."
            if self._margin_is(_DIRECTION_NOT_CHECKED):
                verdict += (
                    f" {_DIRECTION_NOT_CHECKED} either. Set claimed_winner "
                    f"to the system the claim says is better."
                )
            return (
                verdict
                + self._margin_sentence(critical=True)
                + self._unanswered_sentence()
            )
        # Agreement wholly below the floor is said in every branch without a
        # critical finding, before what the margin means.
        below = self._below_floor_sentence()
        floor = f" {below}" if below else ""
        if warnings and self._margin_is(_DIRECTION_NOT_CHECKED):
            verdict = (
                f"No critical findings. {warnings} "
                f"{_plural('warning', warnings)} and {counts['info']} for "
                f"context.{floor} {_DIRECTION_NOT_CHECKED}, so this report "
                f"cannot say whether the margin supports the claim. Set "
                f"claimed_winner to the system the claim says is better."
            )
            others = warnings - 1
            if others:
                says = "says" if others == 1 else "say"
                verdict += (
                    f" Once the direction is checked, report the result with "
                    f"what the other {_plural('warning', others)} {says} "
                    f"attached."
                )
            return verdict + self._unanswered_sentence()
        if warnings and self._borderline_side() is not None:
            # A borderline margin leaves the direction open, so this never
            # says that no problem leaves the conclusion unsupported. Under
            # a direction claim the margin is critical and lands above.
            says = "says" if warnings == 1 else "say"
            return (
                f"No critical findings. {warnings} "
                f"{_plural('warning', warnings)} and {counts['info']} for "
                f"context." + floor
                + self._margin_sentence(critical=False)
                + f" Do not report a direction from it, and report the result "
                f"with what the {_plural('warning', warnings)} {says} "
                f"attached."
                + self._unanswered_sentence()
            )
        if warnings and not below and not any(
            finding.answered for finding in self.findings
        ):
            # Nothing was tested, so this neither clears the conclusion nor
            # asks for it to be reported. The findings say what was missing.
            return (
                f"No critical findings. {warnings} "
                f"{_plural('warning', warnings)} and {counts['info']} for "
                f"context. No check that ran gave an answer, so this report "
                f"has not tested the conclusion."
                + self._margin_sentence(critical=False)
                + self._unanswered_sentence()
            )
        if warnings:
            says = "says" if warnings == 1 else "say"
            reading = below or (
                "The checks that ran did not find a problem that leaves the "
                "conclusion unsupported. That does not mean the eval is sound."
            )
            return (
                f"No critical findings. {warnings} "
                f"{_plural('warning', warnings)} and {counts['info']} for "
                f"context. {reading} Report the result with what the "
                f"{_plural('warning', warnings)} {says} attached."
                + self._margin_sentence(critical=False)
                + self._unanswered_sentence()
            )
        # Checks, not findings. The score check gives one per system.
        ran = len({finding.check for finding in self.findings})
        if ran == 0 and not self.not_run:
            # audit never builds this, since every check lands in one list
            # or the other. A report built by hand can.
            return (
                "This report holds no findings and lists no check that could "
                "not run, so it has tested nothing."
            )
        if ran == 0:
            return "No check could run, so this report has tested nothing."
        if ran == 1:
            tested = (
                "The one check that ran did not find a problem in what it "
                "could test."
            )
        else:
            tested = (
                f"The {ran} checks that ran did not find a problem in what "
                f"they could test."
            )
        # A check that had data it could not use is not a pass, so the
        # verdict does not open as a clean one. Findings that could not
        # answer are warnings or worse and never reach this branch.
        opener = (
            "Not every check could give an answer."
            if any(s.had_data for s in self.not_run)
            else "No critical findings and no warnings."
        )
        return (
            f"{opener} {tested} That does not mean the eval is sound."
            + self._margin_sentence(critical=False)
        )

    def _margin_is(self, title: str) -> bool:
        """Whether the margin finding carries this title."""
        return any(
            finding.check == "compare" and finding.title == title
            for finding in self.findings
        )

    def _borderline_side(self) -> Optional[str]:
        """None unless the margin is borderline. Then the way it points
        against the claimed winner, or an empty string with no winner."""
        for title, side in _BORDERLINE_SIDES.items():
            if self._margin_is(title):
                return side
        return None

    def _margin_sentence(self, critical: bool) -> str:
        """What the margin finding means for the claim, in one sentence.

        The contradicted and not-checked states have their own sentences in
        the verdict. A supported winner is named only when nothing is
        critical, since the critical verdict already says the conclusion is
        unsupported on other grounds.
        """
        winner = self.config.claimed_winner
        side = self._borderline_side()
        if side:
            return (
                f" The headline margin is borderline and points {side} "
                f"{winner}, so its direction is not settled."
            )
        if side is not None:
            return (
                " The headline margin is borderline, so its direction is not "
                "settled."
            )
        if winner is not None and self._margin_is(_MARGIN_UNTESTABLE):
            return (
                f" The claim that {winner} is better cannot be checked on "
                f"this data."
            )
        if (
            winner is not None
            and not critical
            and self._margin_is(_SUPPORTS_CLAIMED_WINNER)
        ):
            return (
                f" The interval on the margin puts {winner} ahead, as the "
                f"claim says."
            )
        return ""

    def _unanswered_sentence(self) -> str:
        """How many checks had data and gave no answer, from the findings.

        Checks in not_run that had data are counted by ``_coverage``.
        """
        count = len({f.check for f in self.findings if not f.answered})
        if not count:
            return ""
        whose = "Its finding says" if count == 1 else "Their findings say"
        return (
            f" {count} {_plural('check', count)} had data and could not give "
            f"an answer. {whose} why."
        )

    def _coverage(self) -> str:
        """Which checks did not run. Empty when the report lists no check
        at all, since the verdict already says nothing was tested."""
        if not self.not_run:
            return "Every check ran." if self.findings else ""
        had = sum(1 for s in self.not_run if s.had_data)
        missing = len(self.not_run) - had
        tail = "It is" if len(self.not_run) == 1 else "They are"
        pronoun = "it" if had == 1 else "they"
        used = (
            f"{had} {_plural('check', had)} had data {pronoun} could not use"
        )
        if missing and had:
            head = (
                f"{missing} {_plural('check', missing)} could not run for "
                f"lack of data and {used}."
            )
        elif missing:
            head = (
                f"{missing} {_plural('check', missing)} could not run for "
                f"lack of data."
            )
        else:
            head = used + "."
        return f"{head} {tail} listed at the end."

    def to_markdown(self) -> str:
        """The report as a Markdown document.

        The summary, titles, details and reasons carry system names, slice
        labels and the claim, all from the client's data. Each goes through
        _markdown, so it renders as the text it is and cannot add a heading,
        a list, a link or raw HTML. The fields of the report are not
        changed. A report with no findings has no Findings heading.
        """
        lines = ["# Eval audit", "", _markdown(self.summary(), block=True), ""]
        if self.findings:
            lines += ["## Findings", ""]
        for position, finding in enumerate(self.findings, start=1):
            lines += [
                f"### {position}. [{finding.severity}] "
                f"{_markdown(finding.title)}",
                "",
                _markdown(finding.detail, block=True),
                "",
            ]
        if self.not_run:
            lines += ["## Checks that could not run", ""]
            lines += [
                f"- **{_markdown(s.title)}**: {_markdown(s.reason)}"
                for s in self.not_run
            ]
            lines.append("")
        return "\n".join(lines)

    def to_html(self) -> str:
        parts = [
            '<section class="evalaudit-report">',
            "<h1>Eval audit</h1>",
            f'<p class="audit-summary">{_escape(self.summary())}</p>',
        ]
        if self.findings:
            parts.append('<ol class="audit-findings">')
        for finding in self.findings:
            parts += [
                f'<li class="audit-finding audit-{finding.severity}">',
                f"<h2>{_escape(finding.title)}</h2>",
                f'<p class="audit-severity">{finding.severity}</p>',
                f"<p>{_escape(finding.detail)}</p>",
                "</li>",
            ]
        if self.findings:
            parts.append("</ol>")
        if self.not_run:
            parts += [
                "<h2>Checks that could not run</h2>",
                '<ul class="audit-not-run">',
            ]
            parts += [
                f"<li><strong>{_escape(s.title)}</strong>: "
                f"{_escape(s.reason)}</li>"
                for s in self.not_run
            ]
            parts.append("</ul>")
        parts.append("</section>")
        return "\n".join(parts)

    def __str__(self) -> str:  # pragma: no cover
        return self.summary()
