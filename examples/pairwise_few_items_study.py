"""False separations from bradley_terry when there are few items.

``bradley_terry`` resamples items, so the number of items is the sample size
behind every interval, however many judgements each item holds. A percentile
interval from a small sample excludes zero more often than its level says.
This script measures how much more often, on models that are equally strong,
where every separable pair is false.

For each design it reports:

    refused       boards that came back with ratings and no interval. Too few
                  items carried a decisive result, or too many resamples left
                  a model unbeaten.
    per pair      share of pairs called separable, over the boards with an
                  interval. A 95% interval should put this near 5%.
    per board     share of those boards with at least one separable pair
    without min   the per pair rate with the minimum on decisive items
                  switched off, for the rows the minimum refuses

Standard errors are in brackets. The per pair one is clustered on the board,
since the six pairs of one board share their models.

The designs. The first block has four models with every one of the six pairs
judged on every item, once or five times, each judgement a fair coin. The
second has two models judged once per item, where a share of the judgements
are ties. The third has one model that is judged on only a few items of a
large board. The minimum counts items over the whole board, so it does not
see that.

Every row has its own fixed seed, chosen before the first run, and every row
that was run is in the table.

Recorded output, the run used for the 0.7.0 release:

    Python 3.13.14, numpy 2.5.2, scipy 1.18.1, pandas 3.0.5, evalaudit 0.7.0
    1000 resamples per fit, nominal 95% per pair, item resampling (the default)

    design       items setting boards  seed refused |      per pair per board   without min |  time
    -----------------------------------------------------------------------------------------------
    round robin      2       5    600  7101     600 |          none      none  38.4% (1.0%) |   48s
    round robin      3       5    600  7102     600 |          none      none  15.9% (0.7%) |   56s
    round robin      5       5    600  7103     600 |          none      none  14.5% (0.8%) |   51s
    round robin      6       1   1000  7104       6 |  10.5% (0.5%)     40.2%               |   62s
    round robin      8       1   1000  7105       0 |   8.4% (0.5%)     32.6%               |   94s
    round robin     12       1   1000  7106       0 |   7.8% (0.4%)     30.6%               |   90s
    round robin     20       1   1000  7107       0 |   6.2% (0.4%)     24.2%               |   87s
    round robin     40       1   1000  7108       0 |   6.0% (0.4%)     24.0%               |  119s
    round robin      6       5   1000  7109       0 |  13.0% (0.6%)     44.5%               |   85s
    round robin      8       5   1000  7110       0 |  10.3% (0.5%)     37.6%               |  100s
    round robin     12       5   1000  7111       0 |   8.4% (0.4%)     32.9%               |  134s
    round robin     20       5   1000  7112       0 |   7.5% (0.4%)     28.9%               |  152s
    round robin     40       5   1000  7113       0 |   5.9% (0.4%)     24.5%               |  318s
    two models      10     0.6   2000  7114    1686 |   2.9% (0.9%)      2.9%   7.6% (0.6%) |  235s
    two models      20     0.6   2000  7115     269 |   5.0% (0.5%)      5.0%               |  149s
    two models      40     0.6   2000  7116       0 |   4.8% (0.5%)      4.8%               |  208s
    thin model       6     0.4   1000  7117     153 |   3.7% (0.5%)      7.9%               |  226s
    thin model      12     0.4   1000  7118       1 |   5.7% (0.6%)      9.5%               |  164s
    thin model      40     0.4   1000  7119       0 |   4.7% (0.5%)      8.8%               |  166s

    total runtime 2545 s

Run it with::

    python examples/pairwise_few_items_study.py
"""

from __future__ import annotations

import sys
import time
from itertools import combinations

import numpy as np
import pandas as pd
import scipy

import evalaudit
from evalaudit import bradley_terry, pairwise

N_BOOT = 1000
CONFIDENCE = 0.95
COLUMNS = ["item_id", "model_a", "model_b", "winner"]

# design, items, judgements per pair per item or share of ties, boards, seed.
# Fixed before running.
ROWS = [
    ("round robin", 2, 5, 600, 7101),
    ("round robin", 3, 5, 600, 7102),
    ("round robin", 5, 5, 600, 7103),
    ("round robin", 6, 1, 1000, 7104),
    ("round robin", 8, 1, 1000, 7105),
    ("round robin", 12, 1, 1000, 7106),
    ("round robin", 20, 1, 1000, 7107),
    ("round robin", 40, 1, 1000, 7108),
    ("round robin", 6, 5, 1000, 7109),
    ("round robin", 8, 5, 1000, 7110),
    ("round robin", 12, 5, 1000, 7111),
    ("round robin", 20, 5, 1000, 7112),
    ("round robin", 40, 5, 1000, 7113),
    ("two models", 10, 0.6, 2000, 7114),
    ("two models", 20, 0.6, 2000, 7115),
    ("two models", 40, 0.6, 2000, 7116),
    ("thin model", 6, 0.4, 1000, 7117),
    ("thin model", 12, 0.4, 1000, 7118),
    ("thin model", 40, 0.4, 1000, 7119),
]


def round_robin(rng, n_items, judgements) -> pd.DataFrame:
    """Four models, every pair judged on every item by a fair coin."""
    pairs = np.array(list(combinations(range(4), 2)))
    which = np.tile(np.repeat(np.arange(6), judgements), n_items)
    names = np.array(list("abcd"))
    first, second = names[pairs[which, 0]], names[pairs[which, 1]]
    heads = rng.random(len(which)) < 0.5
    return pd.DataFrame({
        "item_id": np.repeat(np.arange(n_items), 6 * judgements),
        "model_a": first, "model_b": second,
        "winner": np.where(heads, first, second),
    })


def two_models(rng, n_items, tie_share) -> pd.DataFrame:
    """Two models judged once on every item, with ties."""
    winner = np.where(rng.random(n_items) < 0.5, "a", "b")
    winner = np.where(rng.random(n_items) < tie_share, "tie", winner)
    return pd.DataFrame({
        "item_id": np.arange(n_items), "model_a": "a", "model_b": "b",
        "winner": winner,
    })


def thin_model(rng, n_items, tie_share) -> pd.DataFrame:
    """Three models judged against each other on 100 items, and a fourth
    judged against the first on ``n_items`` items of its own."""
    board = round_robin(rng, 100, 1)
    board = board[(board["model_a"] != "d") & (board["model_b"] != "d")]
    extra = two_models(rng, n_items, tie_share)
    extra = extra.assign(
        item_id=extra["item_id"] + 1000,
        model_b="d",
        winner=extra["winner"].replace({"b": "d"}),
    )
    return pd.concat([board, extra], ignore_index=True)


DESIGNS = {
    "round robin": round_robin,
    "two models": two_models,
    "thin model": thin_model,
}


def measure(design, n_items, setting, boards, seed) -> dict:
    """Counts of false separations over many boards of one design."""
    hits, with_interval = [], 0
    for child in np.random.SeedSequence(seed).spawn(boards):
        rng = np.random.default_rng(child)
        result = bradley_terry(
            DESIGNS[design](rng, n_items, setting), n_boot=N_BOOT,
            confidence=CONFIDENCE, seed=rng,
        )
        if not result.has_interval:
            continue
        with_interval += 1
        table = result.pairs
        if design == "thin model":
            # only the pairs that rest on the few items
            thin = (table["model_a"] == "d") | (table["model_b"] == "d")
            table = table[thin]
        hits.append(table["separable"].mean())
    hits = np.array(hits)
    return {
        "refused": boards - with_interval,
        "pair": hits.mean() if with_interval else np.nan,
        "pair_se": hits.std(ddof=1) / np.sqrt(hits.size) if with_interval > 1 else np.nan,
        "board": (hits > 0).mean() if with_interval else np.nan,
    }


def without_the_minimum(*row) -> dict:
    """The same boards with the rule on decisive items switched off."""
    rule = pairwise._paired_minimum
    pairwise._paired_minimum = lambda confidence: 0
    try:
        return measure(*row)
    finally:
        pairwise._paired_minimum = rule


def _rate(x, se=None) -> str:
    if np.isnan(x):
        return "none"
    return f"{x:.1%}" if se is None else f"{x:.1%} ({se:.1%})"


def main() -> None:
    print(
        f"Python {sys.version.split()[0]}, numpy {np.__version__}, scipy "
        f"{scipy.__version__}, pandas {pd.__version__}, evalaudit "
        f"{evalaudit.__version__}"
    )
    print(
        f"{N_BOOT} resamples per fit, nominal {CONFIDENCE:.0%} per pair, "
        f"item resampling (the default)\n"
    )
    header = (
        f"{'design':<12} {'items':>5} {'setting':>7} {'boards':>6} "
        f"{'seed':>5} {'refused':>7} | {'per pair':>13} {'per board':>9} "
        f"{'without min':>13} | {'time':>5}"
    )
    print(header)
    print("-" * len(header))
    started = time.time()
    for row in ROWS:
        design, n_items, setting, boards, seed = row
        begun = time.time()
        out = measure(*row)
        free = ""
        if out["refused"] > boards / 2:
            loose = without_the_minimum(*row)
            free = _rate(loose["pair"], loose["pair_se"])
        print(
            f"{design:<12} {n_items:>5} {setting:>7} {boards:>6} {seed:>5} "
            f"{out['refused']:>7} | {_rate(out['pair'], out['pair_se']):>13} "
            f"{_rate(out['board']):>9} {free:>13} | "
            f"{time.time() - begun:>4.0f}s",
            flush=True,
        )
    print(f"\ntotal runtime {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
