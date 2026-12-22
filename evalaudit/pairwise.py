"""Which models on your leaderboard are actually in a different position?

A blind pairwise comparison produces a ranking, and the ranking gets
published. Almost nobody publishes what the ranking rests on. Six models make
fifteen pairs, and on the volumes people usually run the data establishes an
order for a few of those pairs. The rest get printed in a line anyway, in an
order the data has not established.

Bradley-Terry is the model underneath every Elo leaderboard. Each model gets
a rating, and the chance one beats another is the logistic of the gap between
their ratings. Fit by maximum likelihood, with one rating pinned at zero
because only differences are identified.

Two things get in the way of a fit, and both show up in real leaderboard
data. Models that split into groups which never played each other have no
common scale at all. And a model that never lost has no finite rating, which
is what a clean sweep against a weak baseline produces. Neither returns
numbers here.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import replace
from typing import Optional

import numpy as np
import pandas as pd

from ._types import (
    _MIN_USABLE_SHARE,
    BTResult,
    _check_confidence,
    _check_n_boot,
    _check_seed,
    _check_unique_columns,
    _plain_label,
    _plural,
)
from .agreement import (
    _closed,
    _quoted,
    _refuse_mixed_ids,
    _refuse_true_beside_one,
)
from .compare import _paired_minimum

__all__ = ["bradley_terry", "to_elo"]

_COLUMNS = ("item_id", "model_a", "model_b", "winner")

# The string a tie is recorded as, matched without regard to case. A missing
# winner counts too, because that is how a spreadsheet records one.
_TIE = "tie"

# Tie policies this builds. "davidson" is recognised and refused on purpose,
# so asking for it gets an explanation rather than a list of valid options
# that quietly omits the treatment a reader came looking for.
_TIE_POLICIES = ("split", "drop")
_TIE_HOOK = "davidson"

# What one bootstrap draw picks up. See bradley_terry for why items is first.
_RESAMPLE_UNITS = ("items", "comparisons")

# Newton on a concave log-likelihood from a sensible start converges in a few
# steps. The cap is here so a resample that comes close to leaving a model
# unbeaten cannot spin. A fit that reaches the cap is reported as not
# converged and is never read as a rating.
_MAX_NEWTON = 100

# The stopping rule, on the largest Newton step, in log-odds. Near the
# maximum Newton converges quadratically, so after a step under 1e-9 the
# iterate is far closer than that to the maximum. 1e-9 in log-odds moves a win
# probability by under 3e-10 and an Elo rating by under 2e-7 points. The size
# of the gradient is not used. On a board with counts in the millions rounding
# alone keeps it above any small fixed number, and on a lopsided board it can
# be tiny a long way from the maximum. A chain of 1e12-to-one sweeps settles
# at log(1e12) between neighbours. A chain of 1e60-to-one sweeps is still
# climbing at the cap and is reported as not converged.
#
# Two ratings whose gap is at or under this are the same as far as the fit can
# tell, so ``_pairs`` reads such a gap as zero.
_NEWTON_STEP_TOL = 1e-9

# The largest change in the gap between two models that met for which a full
# Newton step is sure not to lower the likelihood. See ``_damping``.
_FULL_STEP = 1.79

# Ceiling on each working array the bootstrap allocates, in floats. Resamples
# run in blocks sized to fit under it. One resample costs a weight for every
# comparison and a cell for every ordered pair of models, whichever is more,
# and a block holds as many resamples as fit. A block holds several arrays of
# that size at once, so the peak is a small multiple of the budget. Measured
# with tracemalloc on 40,000 comparisons it was 259 MB at 200 resamples and
# again at 800, where 0.6.0 grew with the resample count. A block is not a
# resample. Every
# resample inside a block is still fitted in the same pass as the others, and
# the blocks are drawn one after another from one generator, so the block
# size does not change which resamples are drawn.
_BLOCK_BUDGET = 4_000_000


def bradley_terry(
    comparisons: pd.DataFrame,
    ties: str = "split",
    reference: Optional[str] = None,
    n_boot: int = 1000,
    confidence: float = 0.95,
    seed: Optional[int] = None,
    resample: str = "items",
) -> BTResult:
    """Fit Bradley-Terry ratings and report which pairs they actually order.

    Parameters
    ----------
    comparisons
        A frame with ``item_id``, ``model_a``, ``model_b`` and ``winner``.
        One row per judgement. ``winner`` names one of the two models, or is
        the string ``"tie"`` in any case. A missing winner is read as a tie,
        since that is how a spreadsheet records one. ``n_missing_winners``
        on the result counts those rows and the summary says how many there
        were. If a blank means the judgement was never made, drop the row
        before fitting, because a tie under ``ties="split"`` gives each
        model half a win.

        ``item_id`` is the sampling cluster, normally the prompt. The fit
        does not read it. The item bootstrap does, and every comparison on
        one item is resampled together. See ``resample``. There is no
        comparison id. Each row is one judgement, so two identical rows
        count as two judgements and nothing is deduplicated. Item ids that
        mix text with other types are refused, since 7 and "7" would count
        as two items. Model names must be present on every row and must all
        be text or all be numbers. Item ids that mix booleans with numbers
        are refused too, and so is a boolean winner beside numbered models,
        since True and 1 are equal in Python and would be read as one.
    ties
        ``"split"`` gives half a win to each side. ``"drop"`` discards the
        tied comparisons. The choice is not cosmetic. Splitting pulls every
        rating toward level, and on data where most comparisons end tied the
        two policies produce ratings that are nowhere near each other, so
        pick the one that matches what a tie meant to your judges.

        Davidson's model is the principled third option. It fits an explicit
        tie parameter instead of assuming a tie is half a win, which is the
        assumption split makes and cannot check. It is not built here.
        Passing ``"davidson"`` raises rather than silently falling back.
    reference
        The model pinned at zero. Defaults to the one with the most
        comparisons, with ties broken alphabetically. The choice changes
        which model reads zero and nothing else. Ratings, the win matrix,
        the interval on every gap and so the separable pairs are all
        unchanged by it.
    n_boot
        Bootstrap resamples for the intervals, a whole number. Items are
        resampled with replacement and the model is refitted on each draw.
        Zero skips the intervals, and then no pair can be called separable,
        which is the finding this function exists to produce.
    confidence
        Nominal coverage of the percentile intervals, default 0.95.
    seed
        Seeds the bootstrap. Set it in anything you publish. It takes
        None, a non-negative whole number, or a numpy SeedSequence or
        Generator. Anything else is refused, whether or not a bootstrap
        runs.
    resample
        What one bootstrap draw picks up. ``"items"``, the default, draws
        item ids with replacement and takes every comparison made on each
        one, so judgements of the same prompt stay together. That is the
        cluster bootstrap. ``"comparisons"`` draws single rows, which treats
        every judgement as independent of every other.

        Changed in 0.3.0, and the change breaks results. Earlier versions
        always resampled comparisons and read ``item_id`` for nothing but a
        count. Supplying item ids says which comparisons share a prompt, so
        they are now used. Where every item carries one comparison the two
        settings draw the same resamples from the same seed and nothing
        moves. Where items carry several, the intervals widen by an amount
        set by how strongly judgements of one prompt agree with each other,
        and fewer pairs may separate. Pass ``"comparisons"`` to reproduce a
        result from an earlier version.

        The item bootstrap needs an item id on every row and at least two
        items, and refuses otherwise. Either bootstrap also needs enough
        items, or comparisons, that carry a decisive result. With fewer the
        ratings come back without intervals. See Notes. Items are numbered
        in the order they first appear, so reordering rows in a way that
        changes that order changes which items a seed draws. The point fit
        does not move, and the intervals move by Monte Carlo error only.

    Returns
    -------
    BTResult

    Notes
    -----
    Ratings are differences. One is pinned at zero to make the fit
    identifiable and the pick is arbitrary, so the level of a single rating
    says nothing and only gaps between models do.

    A pair is separable when the percentile interval on its gap, the
    difference between the two ratings, excludes zero. Both ratings on a
    resample come from one fit, so whatever that fit shares between them
    cancels in the gap, and no choice of reference can move the interval.
    A pair that does not separate is one the data has not established an
    order for. That is a statement about how much was measured, and it does
    not say the two models are level.

    Each gap interval is pointwise. It is built to cover its own pair at the
    stated confidence, with no adjustment for the number of pairs, so the
    chance that every pair's interval covers at once is no higher than that.

    Changed in 0.3.0. Earlier versions called a pair separable when the two
    rating intervals did not overlap. Two rating intervals can overlap while
    the gap between them is well measured, because both ratings carry the
    error of the field average they are measured against. So that test
    undercounted the pairs the data orders, and it established nothing about
    the pairs it left out. In every case checked in the tests, the new test
    separated every pair the old one did, and on some data it separated more.

    The rating intervals are on each rating measured against the average of
    the field, then shifted onto the reference. That keeps their widths from
    turning on which model was pinned.

    Resampling single comparisons treats judgements of one prompt as
    independent, and where prompts carry many comparisons that makes the
    intervals too narrow. This was measured on simulated data shaped like
    MT-Bench's human judgements, six models and 2,575 comparisons over 80
    prompts, where every prompt shifts each model's strength by its own
    normal draw. With a prompt-level spread of 0.5 on the log-odds scale,
    the comparison bootstrap's gap intervals came out 82% as wide as the item
    bootstrap's and covered 88% of the time where 95% was claimed. With a
    spread of 1.0 they were 63.5% as wide, covered 80%, and separated about
    one more pair of the fifteen on average. With no prompt-level spread the
    two agree, and the item bootstrap covered between 93.7% and 94.6% at
    every spread. ``examples/pairwise_cluster_study.py`` reproduces these
    figures.

    The spread on MT-Bench itself was not measured. A width ratio was. On
    the MT-Bench human votes, with the item bootstrap clustered on
    question_id, seed 0 and 2,000 resamples, the mean gap-interval width
    over the fifteen pairs was 1.58 times the comparison bootstrap's mean.
    That is one run of each. It is a ratio of means, not a per-pair figure,
    and it is not an estimate of the spread. ``analysis/mt-bench.md``
    reports its square, 2.48, as a design effect.

    The number of items is the sample size behind the intervals, however
    many judgements each item holds, and ``summary()`` gives it. An interval
    needs at least 5 items that carry a decisive result at 90%, 6 at 95% and
    8 at 99%. That is where a sign test can first reject when one model takes
    every item, and it is the rule ``compare_paired`` has for items that
    differ. An item carries one when some model won more of its comparisons
    there than it lost. Ties alone do not count, and neither do results that
    cancel for every model. With fewer such items the ratings come back with
    NaN bounds, no pair is separable and the summary gives the counts. With
    ``resample="comparisons"`` the same rule counts comparisons.

    The minimum is necessary and it is not enough. Just above it the
    intervals still run narrow. ``examples/pairwise_few_items_study.py`` ran
    1,000 boards a row with four equally strong models and every pair judged
    on every item, once or five times. Every separable pair there is false,
    and a 95% interval should separate 5% of pairs. The share it did
    separate, and the share of boards with a false separation among their
    six pairs, were these.

        items        one judgement          five judgements
                     per pair   per board   per pair   per board
        6 items      10.5%      40.2%       13.0%      44.5%
        8 items       8.4%      32.6%       10.3%      37.6%
        12 items      7.8%      30.6%        8.4%      32.9%
        20 items      6.2%      24.2%        7.5%      28.9%
        40 items      6.0%      24.0%        5.9%      24.5%

    The standard errors in the table are at most 0.6 points. The per board
    share stays near a quarter on large boards, because each of the six
    pairs keeps its own 5% chance. With five judgements on 2, 3 and 5 items,
    which the minimum refuses, the per pair share would have been 38.4%,
    15.9% and 14.5%.

    The minimum counts items over the whole board. A model judged on a few
    items of a large board passes it, and its own gaps rest on those few.
    In the study a fourth model judged against one of three others on 6, 12
    or 40 items of its own, with 40% ties, was falsely separated on 3.7%,
    5.7% and 4.7% of its pairs. That design kept the rate near 5%, and the
    study does not show that every design does.

    A gap of at most 1e-9 log-odds is zero. The fit stops within that of the
    maximum, so it cannot tell a smaller gap from a tie. On a board where
    every pair meets equally often, many resamples tie two models exactly.

    A resample can be undefined the same two ways the full data can, by
    splitting the models into groups or by leaving one unbeaten. Those
    resamples are dropped, and if too many of them are the interval is
    refused rather than taken from the survivors. A resample whose fit does
    not converge, or whose Newton step cannot be solved, is dropped and
    counted the same way, and ``n_boot_unconverged`` says how many there
    were. The fit shortens a step that would move a gap by a lot, so a
    lopsided board climbs to its maximum without overshooting. If the fit on
    the full data still does not converge there are no ratings, and
    ``converged`` is False.
    """
    if ties == _TIE_HOOK:
        raise NotImplementedError(
            "ties='davidson' is not built. Davidson's model treats a tie as "
            "its own outcome with its own parameter, rather than assuming a "
            "tie is worth half a win, and it is the more principled "
            "treatment when ties are common. Use ties='split' or "
            "ties='drop' and say in your write-up which you picked."
        )
    if ties not in _TIE_POLICIES:
        raise ValueError(
            f"ties must be one of {sorted(_TIE_POLICIES)}, got {ties!r}"
        )
    confidence = _check_confidence(confidence)
    n_boot = _check_n_boot(n_boot, allow_zero=True)
    _check_seed(seed)
    if resample not in _RESAMPLE_UNITS:
        raise ValueError(
            f"resample must be one of {sorted(_RESAMPLE_UNITS)}, got "
            f"{resample!r}"
        )

    data = _clean(comparisons)
    models = sorted(set(data["model_a"]) | set(data["model_b"]))
    index = {m: k for k, m in enumerate(models)}

    used = _apply_tie_policy(data, ties)
    if used.empty:
        raise ValueError(
            "every comparison was a tie and ties='drop' discarded all of "
            "them, so there is nothing left to fit. Use ties='split' to give "
            "each side half a win."
        )

    rows = _Rows.build(used, index)
    credit = rows.credit_matrix()
    counts = credit + credit.T

    reference = _pick_reference(models, counts, reference)
    ref = index[reference]

    groups = _components(counts > 0, models)
    connected = len(groups) == 1
    undefeated_groups, winless_groups = ((), ())
    if connected:
        undefeated_groups, winless_groups = _separated_sets(
            credit > 0, models
        )
    undefeated = _members(undefeated_groups, models)
    winless = _members(winless_groups, models)

    totals = counts.sum(axis=1)
    shared = dict(
        reference=reference,
        ties=ties,
        n_models=len(models),
        n_comparisons=int(len(used)),
        n_ties=int(_is_tie(data["winner"]).sum()),
        n_dropped=int(len(data) - len(used)),
        n_items=int(used["item_id"].nunique()),
        n_missing_item_ids=int(used["item_id"].isna().sum()),
        n_pairs=len(models) * (len(models) - 1) // 2,
        connected=connected,
        comparable_groups=groups,
        undefeated=undefeated,
        winless=winless,
        confidence=confidence,
        n_boot=n_boot,
        resample=resample,
        n_missing_winners=int(data["winner"].astype("object").isna().sum()),
        undefeated_groups=undefeated_groups,
        winless_groups=winless_groups,
    )

    if not connected or undefeated:
        return _refused(models, totals, shared)

    fitted, converged = _fit(credit[None])
    if not converged[0]:
        shared["converged"] = False
        return _refused(models, totals, shared)
    centred = fitted[0]
    rating = centred - centred[ref]

    draws = None
    n_unconverged = 0
    if n_boot:
        clusters, n_clusters = _clusters(used, resample)
        n_decisive = rows.decisive_clusters(clusters, n_clusters)
        needed = _paired_minimum(confidence)
        shared["n_resampled"] = n_clusters
        shared["n_decisive"] = n_decisive
        shared["n_decisive_needed"] = needed
        if n_decisive >= needed:
            draws, n_unconverged = _bootstrap(
                rows, clusters, n_clusters, n_boot, seed
            )
    usable = 0 if draws is None else len(draws)
    shared["n_boot_usable"] = usable
    shared["n_boot_unconverged"] = n_unconverged
    if usable < _MIN_USABLE_SHARE * n_boot or usable < 2:
        draws = None

    lo, hi = _rating_intervals(draws, centred[ref], confidence)

    order = np.argsort(-rating, kind="stable")
    names = [models[k] for k in order]
    ratings = pd.DataFrame({
        "model": names,
        "rating": rating[order],
        "ci_low": np.full(len(models), np.nan) if lo is None else lo[order],
        "ci_high": np.full(len(models), np.nan) if hi is None else hi[order],
        "n_comparisons": totals[order].round().astype(int),
    })
    pairs = _pairs(rating, draws, counts, models, confidence)

    return BTResult(
        ratings=ratings,
        win_matrix=_win_matrix(rating[order], names),
        separable_pairs=_separable(pairs),
        pairs=pairs,
        **shared,
    )


def to_elo(
    bt_result: BTResult, scale: float = 400, base: float = 1500
) -> BTResult:
    """Put Bradley-Terry ratings on the Elo scale, intervals included.

    Elo is what a leaderboard audience expects to read, and it is the same
    numbers stretched. A gap of ``scale`` points means the better model takes
    ten decisive comparisons out of eleven, which is where 400 comes from.

    Leaderboards publish Elo without intervals. Publishing them with
    intervals is the reason this function exists, so the interval on every
    rating is carried across the same affine change of units the rating is,
    and the interval on every gap is stretched with the gap. That leaves the
    win matrix and the separable pairs exactly as they were, since
    stretching a scale by a positive factor cannot move an interval across
    zero.

    ``base`` lands on the reference model. It is a display choice with no
    content, the same way the reference is.

    Every other field of the result is carried across unchanged, and the
    frames on the new result are copies, so editing one leaves the other
    alone.
    """
    if not isinstance(bt_result, BTResult):
        raise ValueError("to_elo takes a BTResult from bradley_terry")
    if bt_result.is_elo:
        raise ValueError(
            "this result is already on the Elo scale. Convert the "
            "Bradley-Terry result instead of converting twice."
        )
    if not _is_real(scale) or not math.isfinite(scale) or scale <= 0:
        raise ValueError(
            f"scale must be a finite positive number, got {scale!r}. Pass "
            f"the Elo gap that makes a ten to one favourite, 400 by "
            f"convention."
        )
    if not _is_real(base) or not math.isfinite(base):
        raise ValueError(
            f"base must be a finite number, got {base!r}. Pass the rating "
            f"the reference model should read, 1500 by convention."
        )

    factor = scale / math.log(10.0)

    ratings = bt_result.ratings.copy()
    for column in ("rating", "ci_low", "ci_high"):
        ratings[column] = base + ratings[column] * factor

    separable = bt_result.separable_pairs.copy()
    every = None if bt_result.pairs is None else bt_result.pairs.copy()
    for table in (separable, every):
        if table is None:
            continue
        for column in ("difference", "ci_low", "ci_high"):
            table[column] = table[column] * factor

    # replace() carries every field not named here, so a field added to
    # BTResult later cannot fall back to its default on the Elo result.
    return replace(
        bt_result,
        ratings=ratings,
        win_matrix=bt_result.win_matrix.copy(),
        separable_pairs=separable,
        pairs=every,
        elo_scale=float(scale),
        elo_base=float(base),
    )


# --------------------------------------------------------------------------
# Input handling
# --------------------------------------------------------------------------

def _is_real(x) -> bool:
    """A real number that is not a bool."""
    return isinstance(x, numbers.Real) and not isinstance(x, (bool, np.bool_))


def _name_kind(name) -> str:
    """What sort of value a model name is, for the mixed-type check."""
    if isinstance(name, (bool, np.bool_)):
        return "boolean"
    if isinstance(name, str):
        return "text"
    if isinstance(name, numbers.Number):
        return "number"
    return type(name).__name__

def _is_tie(winner: pd.Series) -> pd.Series:
    """True where the row records a tie.

    A missing winner and the literal word both count. Case is ignored, since
    the column is typed by hand as often as it is generated.
    """
    text = winner.astype("object")
    missing = text.isna()
    words = text.where(~missing, "").astype(str).str.strip().str.lower()
    return missing | (words == _TIE)


def _plain_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """A copy with categorical and nullable columns read as plain values.

    A categorical column refuses to be compared with one whose categories
    differ, and a nullable column, such as the ones convert_dtypes makes,
    turns a missing winner into pd.NA, which has no truth value. As object
    columns with None for a missing value, both read the way a plain frame
    does. Other columns, the default string columns of pandas 3 among them,
    are copied as they are.
    """
    data = frame.copy()
    for column in data.columns:
        if _needs_plain(data[column].dtype):
            values = data[column].astype(object)
            data[column] = values.where(values.notna(), None)
    return data


def _needs_plain(dtype) -> bool:
    return isinstance(dtype, pd.CategoricalDtype) or (
        not isinstance(dtype, np.dtype)
        and getattr(dtype, "na_value", None) is pd.NA
    )


def _clean(comparisons: pd.DataFrame) -> pd.DataFrame:
    """Validate and copy. Every check here is a data-entry mistake."""
    if not isinstance(comparisons, pd.DataFrame):
        raise ValueError("comparisons must be a pandas DataFrame")

    missing = [c for c in _COLUMNS if c not in comparisons.columns]
    if missing:
        raise ValueError(
            f"comparisons is missing required column(s): {', '.join(missing)}. "
            f"Expected {', '.join(_COLUMNS)}, where winner names one of the "
            f"two models or is {_TIE!r}."
        )
    _check_unique_columns(comparisons, _COLUMNS, "comparisons")

    data = _plain_columns(comparisons.loc[:, list(_COLUMNS)])
    if data.empty:
        raise ValueError("comparisons must not be empty")

    for column in ("model_a", "model_b"):
        blank = data[column].astype("object").isna()
        if blank.any():
            first = _first_row(data, blank)
            n_blank = int(blank.sum())
            which = "the one" if n_blank == 1 else "the first"
            raise ValueError(
                f"{column} must name a model on every row, got a missing "
                f"value on {n_blank} of {len(data)} "
                f"{_plural('row', len(data))}, {which} on item "
                f"{first['item_id']!r}. Fill in the model names or drop "
                f"those rows before fitting."
            )

    kinds = {}
    for name in pd.concat([data["model_a"], data["model_b"]]):
        kinds.setdefault(_name_kind(name), _plain_label(name))
    if len(kinds) > 1:
        shown = " and ".join(
            f"{kind} such as {name!r}" for kind, name in kinds.items()
        )
        raise ValueError(
            f"model names must all be text or all be numbers, got {shown}. "
            f"Convert both model columns and the winner column to one type, "
            f"for example with .astype(str)."
        )

    ids = data["item_id"]
    _refuse_mixed_ids(ids[ids.notna()].to_numpy(), "item_id")

    same = data["model_a"] == data["model_b"]
    if same.any():
        first = _first_row(data, same)
        raise ValueError(
            f"comparisons pits a model against itself on item "
            f"{_quoted(first['item_id'])}, where both sides are "
            f"{_closed(_quoted(first['model_a']))} There is no rating to "
            f"learn from that."
        )

    models = set(data["model_a"]) | set(data["model_b"])
    reserved = sorted(
        m for m in models if str(m).strip().lower() == _TIE
    )
    if reserved:
        raise ValueError(
            f"a model is called {_plain_label(reserved[0])!r}, and {_TIE!r} "
            f"is how this reads a tie in the winner column. Rename the model."
        )

    tie = _is_tie(data["winner"])
    # The winner names one of the two, so True, meant as "model_a won",
    # would find the model 1.
    _refuse_true_beside_one(
        pd.concat([
            data["model_a"].astype(object), data["model_b"].astype(object),
            data["winner"][~tie].astype(object),
        ]).to_numpy(),
        "model_a, model_b and winner", "the three columns", "model",
    )
    on_offer = (data["winner"] == data["model_a"]) | (
        data["winner"] == data["model_b"]
    )
    bad = ~tie & ~on_offer
    if bad.any():
        # judge.py imports this module, so its quoting is fetched here.
        from .judge import _quoted_apart

        first = _first_row(data, bad)
        # A column of whole answers passed as names would put each answer
        # into the message, so each value is cut short. A winner that is a
        # near copy of a model's name is shown where the two differ.
        winner, model_a, model_b = _quoted_apart(
            [first["winner"], first["model_a"], first["model_b"]]
        )
        raise ValueError(
            f"comparisons has a winner that was not on offer: item "
            f"{_quoted(first['item_id'])} names {winner}, which is neither "
            f"{model_a} nor {_closed(model_b)} Use {_TIE!r} or leave it "
            f"empty to record a tie."
        )
    return data


def _first_row(data: pd.DataFrame, where) -> dict:
    """The first row where ``where`` holds, as plain values for a message.

    A row read out of a frame holds numpy scalars, whose reprs print as
    np.int64(0) and np.str_('B').
    """
    row = data[where].iloc[0]
    return {column: _plain_label(row[column]) for column in data.columns}


def _apply_tie_policy(data: pd.DataFrame, ties: str) -> pd.DataFrame:
    if ties == "drop":
        return data[~_is_tie(data["winner"])]
    return data


def _pick_reference(models, counts, reference) -> str:
    """The model pinned at zero.

    Defaults to the most compared one, which is the best measured, with ties
    broken alphabetically so the same frame always gives the same answer.
    The choice moves nothing except which model reads zero.
    """
    if reference is not None:
        _refuse_true_beside_one(
            pd.Series([reference, *models], dtype=object).to_numpy(),
            "reference and the model names", "both", "model",
        )
        if reference not in models:
            raise ValueError(
                f"reference {reference!r} is not one of the models compared: "
                f"{', '.join(map(str, models))}"
            )
        return reference
    totals = counts.sum(axis=1)
    return models[int(np.lexsort((models, -totals))[0])]


class _Rows:
    """The comparisons as index arrays, ready to be resampled.

    One entry per row of the frame, carrying which models met and how much
    credit each took. A split tie is half a win each way, which is why the
    credits are floats rather than a winner index.
    """

    def __init__(self, a, b, credit_a, credit_b, n_models):
        self.a = a
        self.b = b
        self.credit_a = credit_a
        self.credit_b = credit_b
        self.n_models = n_models

    @classmethod
    def build(cls, used: pd.DataFrame, index) -> "_Rows":
        a = used["model_a"].map(index).to_numpy(dtype=np.intp)
        b = used["model_b"].map(index).to_numpy(dtype=np.intp)
        tie = _is_tie(used["winner"]).to_numpy()
        a_won = (used["winner"] == used["model_a"]).to_numpy()

        credit_a = np.where(tie, 0.5, a_won.astype(float))
        credit_b = np.where(tie, 0.5, 1.0 - a_won.astype(float))
        return cls(a, b, credit_a, credit_b, len(index))

    def __len__(self) -> int:
        return len(self.a)

    def credit_matrix(self) -> np.ndarray:
        """The full-data credits, as a (models, models) array."""
        return self.credits(np.ones((1, len(self))))[0]

    def decisive_clusters(self, clusters: np.ndarray, n_clusters: int) -> int:
        """How many clusters carry a decisive result.

        One does when some model won more of its comparisons in it than it
        lost. With only ties, or with results that cancel for every model,
        each model's credit in the cluster is what level models would share.
        The fit then learns nothing from it about which is stronger.
        """
        m = self.n_models
        ahead = self.credit_a - self.credit_b
        net = np.bincount(
            clusters * m + self.a, weights=ahead, minlength=n_clusters * m
        )
        net -= np.bincount(
            clusters * m + self.b, weights=ahead, minlength=n_clusters * m
        )
        # Credits are halves and wholes, so a net of zero is exactly zero.
        return int((net.reshape(n_clusters, m) != 0).any(axis=1).sum())

    def credits(self, weights: np.ndarray) -> np.ndarray:
        """Credits for a block of resamples, in one pass.

        ``weights`` is (blocks, rows), how many times each row was drawn into
        each resample. Holding the shape at one column per row is what lets a
        cluster resample, which takes a different number of rows every time,
        go through the same pass as a row resample. Every resample in the
        block is tallied by two bincounts over a flattened index, one for
        each direction of credit, so the number of numpy calls does not
        depend on how many resamples are in the block.
        """
        blocks, _ = weights.shape
        m = self.n_models
        cell = m * m
        offset = (np.arange(blocks) * cell)[:, None]

        forward = offset + (self.a * m + self.b)[None, :]
        backward = offset + (self.b * m + self.a)[None, :]

        flat = np.bincount(
            forward.ravel(),
            weights=(weights * self.credit_a).ravel(),
            minlength=blocks * cell,
        )
        flat += np.bincount(
            backward.ravel(),
            weights=(weights * self.credit_b).ravel(),
            minlength=blocks * cell,
        )
        return flat.reshape(blocks, m, m)


def _clusters(used: pd.DataFrame, resample: str):
    """Which rows a bootstrap draw takes together, as (codes, count).

    For ``"comparisons"`` every row is its own cluster. For ``"items"`` the
    rows sharing an item id are one cluster, numbered in order of first
    appearance, so a frame whose ids are all distinct numbers its rows
    0, 1, 2 and draws exactly what the comparison bootstrap draws.
    """
    if resample == "comparisons":
        return np.arange(len(used)), len(used)

    ids = used["item_id"]
    missing = ids.isna()
    if missing.any():
        first = _first_row(used, missing)
        n_missing = int(missing.sum())
        which = "the one" if n_missing == 1 else "the first"
        raise ValueError(
            f"item_id is missing on {n_missing} of {len(used)} "
            f"{_plural('comparison', len(used))}, {which} between "
            f"{first['model_a']!r} and {first['model_b']!r}. The bootstrap "
            f"resamples whole items, so it needs to know which item every "
            f"comparison belongs to. Fill in the item ids, or pass "
            f"resample='comparisons' to resample comparisons one at a time, "
            f"which treats every judgement as independent."
        )

    codes, uniques = pd.factorize(ids, sort=False)
    if len(uniques) < 2:
        raise ValueError(
            f"every comparison was made on one item, "
            f"{_plain_label(uniques[0])!r}. The "
            f"bootstrap resamples whole items, so it would draw that item "
            f"every time and return intervals of width zero, which would "
            f"claim the ratings are known exactly. Pass "
            f"resample='comparisons' to resample comparisons one at a time, "
            f"and read the intervals knowing they treat judgements of one "
            f"prompt as independent."
        )
    return codes.astype(np.intp), len(uniques)


# --------------------------------------------------------------------------
# The fit
# --------------------------------------------------------------------------

def _fit(credit: np.ndarray):
    """Maximum likelihood ratings for a stack of credit matrices.

    Returns ``(ratings, converged)``. ``ratings`` is (blocks, models) on the
    mean-centred scale and ``converged`` is one bool per matrix. A matrix
    with ``converged`` False did not reach the maximum, and its ratings are
    wherever the solver stopped. Callers must not report them.

    Newton's method on the mean-centred parameterisation. The likelihood is
    concave and flat along the direction that adds a constant to every
    rating, so the Hessian is singular by exactly that one direction. Adding
    1/m to every entry fills it in without touching the rest. A long step is
    shortened by ``_damping``, so no step lowers the likelihood. A full step
    can overshoot on a lopsided board, far enough that every weight rounds to
    zero and the next system has no solution.

    The gradient is built from losses times the chance of a win, less wins
    times the chance of a loss. Both chances come straight from the sigmoid,
    so a pair at odds of a million to one keeps its full precision.
    Subtracting the wins from the expected wins would lose it.

    Each matrix stops on its own. It is done when its Newton step falls under
    ``_NEWTON_STEP_TOL`` in every rating. A matrix that is done is left where
    it is, so it gets the same ratings whatever else shares its block. A
    matrix still moving after ``_MAX_NEWTON`` steps, or whose Newton step
    cannot be solved for, comes back with ``converged`` False and leaves the
    others alone.

    The two centring lines are defensive and nothing turns on them. The
    gradient already sums to zero at every point, because what a pair adds
    to one model it takes from the other, so the projection and the
    recentring only stop rounding error accumulating across steps. Deleting
    either one changes no answer this package produces, which is to say no
    test can tell the difference and none should try.

    The loop is over Newton steps, not over resamples. Every resample in
    ``credit`` that is still moving takes each step at the same time.
    """
    blocks, m, _ = credit.shape
    lost = np.transpose(credit, (0, 2, 1))
    n = credit + lost
    r = np.zeros((blocks, m))
    converged = np.zeros(blocks, dtype=bool)
    live = np.arange(blocks)

    for step in range(_MAX_NEWTON + 1):
        here = r[live]
        win = _sigmoid(here[:, :, None] - here[:, None, :])
        loss = np.transpose(win, (0, 2, 1))

        gradient = (lost[live] * win - credit[live] * loss).sum(axis=2)
        gradient -= gradient.mean(axis=1, keepdims=True)

        hessian = -(n[live] * win * loss)
        _fill_diagonal(hessian, 0.0)
        _fill_diagonal(hessian, -hessian.sum(axis=2))
        hessian += 1.0 / m

        move = _newton_steps(hessian, gradient)
        solved = np.isfinite(move).all(axis=1)
        live, move = live[solved], move[solved]
        settled = np.max(np.abs(move), axis=1) < _NEWTON_STEP_TOL
        if step == _MAX_NEWTON:
            # the last pass only asks whether the steps taken were enough
            converged[live[settled]] = True
            break

        moved = r[live] - move * _damping(move, n, live)[:, None]
        moved -= moved.mean(axis=1, keepdims=True)
        r[live] = moved

        converged[live[settled]] = True
        live = live[~settled]
        if not live.size:
            break

    return r, converged


def _newton_steps(hessian: np.ndarray, gradient: np.ndarray) -> np.ndarray:
    """The Newton step of every matrix in a stack, NaN where there is none.

    numpy refuses the whole stack when one matrix in it is singular, so the
    singular ones are found and the others are solved without them.
    """
    try:
        return np.linalg.solve(hessian, gradient[:, :, None])[:, :, 0]
    except np.linalg.LinAlgError:
        sign, _ = np.linalg.slogdet(hessian)
        good = sign != 0
        step = np.full(gradient.shape, np.nan)
        step[good] = np.linalg.solve(
            hessian[good], gradient[good][:, :, None]
        )[:, :, 0]
        return step


def _damping(move: np.ndarray, n: np.ndarray, live: np.ndarray) -> np.ndarray:
    """The share of each Newton step to take, so that none goes downhill.

    Let D be the largest change a full step makes to the gap between two
    models that met. Along the step the curvature of the log-likelihood
    changes by at most a factor of exp(D t) at a share t, since the weight
    p(1 - p) changes by at most exp(x) when its gap moves by x. With that
    bound the share log(1 + D) / D is the best guaranteed one, and it always
    raises the likelihood. A full step does too while
    (exp(D) - D - 1) / D^2 is at most 1, which holds up to D = 1.79.
    ``n`` holds the games of every matrix in the block and ``live`` says
    which ones ``move`` is for.
    """
    share = np.ones(len(move))
    # No gap changes by more than the spread of the step, so most blocks stop
    # here.
    far = np.flatnonzero(move.max(axis=1) - move.min(axis=1) > _FULL_STEP)
    if not far.size:
        return share
    change = np.abs(move[far][:, :, None] - move[far][:, None, :])
    largest = np.where(n[live[far]] > 0, change, 0.0).max(axis=(1, 2))
    share[far] = np.where(
        largest > _FULL_STEP,
        np.log1p(largest) / np.maximum(largest, _FULL_STEP),
        1.0,
    )
    return share


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _fill_diagonal(stack: np.ndarray, value) -> None:
    """Set the diagonal of every matrix in a (blocks, m, m) stack."""
    np.einsum("bii->bi", stack)[...] = value


# --------------------------------------------------------------------------
# Whether a fit exists at all
# --------------------------------------------------------------------------

def _reachable(adjacency: np.ndarray) -> np.ndarray:
    """Transitive closure of a stack of boolean adjacency matrices.

    Repeated squaring, so the number of passes is the log of the model count
    rather than the model count. Every matrix in the stack closes at once.

    Why the product is taken in float64. Entry (i, j) of the product counts
    the models k with i reaching k and k reaching j, so it is a whole number
    from 0 to m. Every partial sum along the way is also a whole number no
    larger than m. float64 holds every whole number below 2**53 exactly, so
    the count is exact, and nonzero exactly when a path exists, for any m
    below 2**53. An m by m array that large cannot be allocated. Up to 0.6.0
    the product was taken in uint8, which counts modulo 256. A count of
    exactly 256 or 512 read as zero, and from 258 models up a connected
    graph could be called disconnected. The float64 product also runs on
    BLAS, which uint8 does not.
    """
    m = adjacency.shape[-1]
    reach = adjacency | np.eye(m, dtype=bool)
    for _ in range(max(1, int(np.ceil(np.log2(max(m, 2)))))):
        paths = reach.astype(np.float64)
        reach = reach | (paths @ paths > 0)
    return reach


def _components(played: np.ndarray, models) -> tuple:
    """The groups of models joined by chains of comparisons.

    One group means every model can be reached from every other, which is
    what putting them on a single scale requires.
    """
    reach = _reachable(played[None])[0]
    groups, seen = [], set()
    for i, name in enumerate(models):
        if name in seen:
            continue
        members = tuple(models[j] for j in np.flatnonzero(reach[i]))
        seen.update(members)
        groups.append(members)
    return tuple(groups)


def _separated_sets(beat: np.ndarray, models):
    """Every group that never lost outside itself, and every one that never won.

    By Ford's condition, the maximum exists and is unique when every model
    is reachable from every other through a chain of wins. When it is not, some
    group of models never lost to anything outside it, and its ratings run
    off to infinity. Both ends are returned because they read as different
    findings. One model that never lost and one that never won are the two
    shapes this takes in practice, and they call for different sentences.

    Returns two tuples of groups, each group a tuple of model names in model
    order. A group is a set of models that all reach each other through
    wins. Several groups can be unbeaten at once, for instance two models
    that each swept the field and never met, and all of them are returned.
    """
    reach = _reachable(beat[None])[0]
    strong = reach & reach.T
    if strong.all():
        return (), ()

    everyone = np.arange(len(models))
    groups, seen = [], set()
    for i in everyone:
        if i in seen:
            continue
        group = np.flatnonzero(strong[i])
        seen.update(group.tolist())
        groups.append(group)

    def closed(arrows):
        """The groups with no arrow coming in from outside."""
        out = []
        for group in groups:
            outside = np.setdiff1d(everyone, group)
            if not arrows[np.ix_(outside, group)].any():
                out.append(tuple(models[j] for j in group))
        return tuple(out)

    return closed(beat), closed(beat.T)


def _members(groups, models) -> tuple:
    """Every model in any of ``groups``, in model order."""
    inside = {name for group in groups for name in group}
    return tuple(name for name in models if name in inside)


# --------------------------------------------------------------------------
# The bootstrap
# --------------------------------------------------------------------------

def _bootstrap(rows, clusters, n_clusters, n_boot, seed):
    """Refitted ratings on every usable resample, one row per resample.

    Returns ``(draws, n_unconverged)``. A resample is usable when it has a
    maximum and the fit reached it. Resamples whose fit did not converge are
    dropped and counted, the same as resamples with no maximum at all.

    Each resample draws ``n_clusters`` cluster numbers with replacement and
    weights every row by how many times its cluster came up. That is the
    cluster bootstrap, taking every row of each drawn cluster, with the
    shape held at one column per row. When every row is its own cluster the
    weights are the row counts of an ordinary row bootstrap, and the credits
    are the same ones summing the drawn rows would give.

    Every draw is fitted on the mean-centred scale. The matrix is kept whole,
    because the interval on each rating and the interval on each gap are
    both read off it.
    """
    rng = np.random.default_rng(seed)
    n_models = rows.n_models
    per_resample = max(len(rows), n_clusters, n_models * n_models, 1)
    block = max(1, int(_BLOCK_BUDGET // per_resample))

    kept = []
    unconverged = 0
    drawn = 0
    while drawn < n_boot:
        size = min(block, n_boot - drawn)
        draws = rng.integers(0, n_clusters, size=(size, n_clusters))
        tally = (np.arange(size)[:, None] * n_clusters + draws).ravel()
        times = np.bincount(tally, minlength=size * n_clusters).reshape(
            size, n_clusters
        )
        credit = rows.credits(times[:, clusters])

        usable = _usable(credit)
        if usable.any():
            fitted, converged = _fit(credit[usable])
            kept.append(fitted[converged])
            unconverged += int((~converged).sum())
        drawn += size

    if not kept:
        return np.empty((0, n_models)), unconverged
    return np.concatenate(kept, axis=0), unconverged


def _rating_intervals(draws, ref_centred, confidence):
    """Percentile intervals on each rating, on the reported scale.

    The draws are on each rating against the average of the field. Shifting
    by the reference's own centred rating at the end puts them on the
    reported scale without letting the choice of reference change their
    widths.
    """
    if draws is None:
        return None, None
    tail = (1 - confidence) / 2
    lo = np.percentile(draws, 100 * tail, axis=0) - ref_centred
    hi = np.percentile(draws, 100 * (1 - tail), axis=0) - ref_centred
    return lo, hi


def _usable(credit: np.ndarray) -> np.ndarray:
    """Which resamples in a block have a maximum at all.

    The same two conditions the full data has to meet. Every model reachable
    from every other by having played, and every model reachable from every
    other by having won.
    """
    beat = credit > 0
    played = beat | np.transpose(beat, (0, 2, 1))
    connected = _reachable(played).all(axis=(1, 2))
    reach = _reachable(beat)
    strong = (reach & np.transpose(reach, (0, 2, 1))).all(axis=(1, 2))
    return connected & strong


# --------------------------------------------------------------------------
# Output tables
# --------------------------------------------------------------------------

def _win_matrix(rating: np.ndarray, names) -> pd.DataFrame:
    """Modelled P(row beats column), in rating order.

    The diagonal is NaN. A model's chance against itself is a half by
    construction and means nothing, and printing 0.5 down the diagonal
    invites a reader to treat it as a measurement.
    """
    matrix = _sigmoid(rating[:, None] - rating[None, :])
    np.fill_diagonal(matrix, np.nan)
    return pd.DataFrame(matrix, index=list(names), columns=list(names))


_PAIR_COLUMNS = [
    "model_a", "model_b", "difference", "ci_low", "ci_high",
    "p_a_beats_b", "n_head_to_head",
]
_ALL_PAIR_COLUMNS = _PAIR_COLUMNS + ["separable"]


def _pairs(rating, draws, counts, models, confidence) -> pd.DataFrame:
    """Every pair, higher-rated model first, with an interval on the gap.

    The gap on each resample is a difference of two ratings from one fit, so
    anything that fit adds to both cancels. The interval is taken on that
    difference directly. Differencing two rating intervals instead would
    count the error the ratings share twice.

    A pair is separable when the interval excludes zero. Without an interval
    no pair is. A gap the fit cannot tell from zero is zero, on the data and
    on each resample, before any percentile is taken. See ``_zero_rounding``.
    """
    i, j = np.triu_indices(len(models), 1)
    ahead = rating[i] > rating[j]
    top = np.where(ahead, i, j)
    bottom = np.where(ahead, j, i)
    gap = _zero_rounding(rating[top] - rating[bottom])

    if draws is None:
        low = np.full(len(top), np.nan)
        high = np.full(len(top), np.nan)
        separable = np.zeros(len(top), dtype=bool)
    else:
        tail = (1 - confidence) / 2
        spread = _zero_rounding(draws[:, top] - draws[:, bottom])
        # Again on the bounds. 100 * tail is a few 1e-15 off its decimal, so a
        # bound that lands on a tied resample picks up that share of the next
        # gap along.
        low = _zero_rounding(np.percentile(spread, 100 * tail, axis=0))
        high = _zero_rounding(np.percentile(spread, 100 * (1 - tail), axis=0))
        separable = (low > 0) | (high < 0)

    table = pd.DataFrame({
        "model_a": [models[k] for k in top],
        "model_b": [models[k] for k in bottom],
        "difference": gap,
        "ci_low": low,
        "ci_high": high,
        "p_a_beats_b": _sigmoid(gap),
        "n_head_to_head": np.round(counts[top, bottom]).astype(int),
        "separable": separable,
    })
    return (
        table.sort_values("difference", ascending=False, kind="mergesort")
        .reset_index(drop=True)
    )


def _zero_rounding(gap: np.ndarray) -> np.ndarray:
    """Gaps with the ones at or under the fit's own tolerance set to zero.

    The fit stops within ``_NEWTON_STEP_TOL`` of the maximum, so it cannot
    tell a smaller gap from a tie. On a board where every pair meets equally
    often many resamples tie two models exactly, and the solver returns the
    tie as a few 1e-17 either side of zero. Read as it stands, a bound of
    5.6e-17 would exclude zero.
    """
    return np.where(np.abs(gap) <= _NEWTON_STEP_TOL, 0.0, gap)


def _separable(pairs: pd.DataFrame) -> pd.DataFrame:
    """The rows of ``pairs`` whose gap interval excludes zero."""
    return (
        pairs[pairs["separable"]]
        .drop(columns="separable")
        .reset_index(drop=True)
    )


def _refused(models, totals, shared) -> BTResult:
    """A result with no ratings in it.

    The models, their comparison counts and the reason are all still here.
    What is missing is the ranking, because the data does not carry one.
    """
    order = np.argsort(-totals, kind="stable")
    names = [models[k] for k in order]
    nan = np.full(len(models), np.nan)
    ratings = pd.DataFrame({
        "model": names,
        "rating": nan,
        "ci_low": nan.copy(),
        "ci_high": nan.copy(),
        "n_comparisons": totals[order].round().astype(int),
    })
    empty = pd.DataFrame(
        np.full((len(models), len(models)), np.nan),
        index=names, columns=names,
    )
    return BTResult(
        ratings=ratings,
        win_matrix=empty,
        separable_pairs=pd.DataFrame(columns=_PAIR_COLUMNS),
        pairs=pd.DataFrame(columns=_ALL_PAIR_COLUMNS),
        n_boot_usable=0,
        **shared,
    )
