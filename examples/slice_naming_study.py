"""How often judge_validation names a slice when the judge is uniform.

``judge_validation`` names the worst slice when the slice holds at least 30
items and its own interval sits wholly below the interval on the overall
figure. ``audit`` reads that slice, and every other slice of 30 items or
more below the overall interval, against the judge threshold. It raises a
critical finding when the interval of any of them does not also sit wholly
above that line. This script measures
how often a slice is named when there is nothing to find. The judge is equally
accurate on every item, and the slices are cut with no relation to the
items, so every slice named here is named by chance.

Each eval draws a human label for every item, 1 with probability ``ones``
and 0 otherwise. The judge gives that label with probability ``accuracy``
and the other label otherwise, the same on every item. The items are cut
into ``slices`` slices of ``items`` items each. ``judge_validation`` runs at
95% with the package default of 1,000 resamples.

``named`` is the share of evals where ``slice_is_distinguishable`` is True,
which is the most often ``audit`` would give the critical finding. ``audit``
gives it only when the interval of some slice it counts does not also sit
wholly above the judge threshold.
``thin`` is the share where only slices of fewer than 30 items sat below
the overall interval, which the summary calls provisional. ``s.e.`` belongs
to whichever of the two applies at that slice size.

Seeds were fixed before the first run. Rerun the script and you get the
same table. The rows run in parallel, four at a time.

Recorded output, the run used for the 0.7.0 release. The time after each
row is wall-clock time with other work running on the machine.

    Python 3.13.14, numpy 2.5.2, scipy 1.18.1, pandas 3.0.5
    95%, B = 1000 resamples per interval, R = 1000 evals per row, seed 2711

    accuracy  ones  slices  items | named   thin    s.e.
    --------------------------------------------------------
        0.85  0.50       5     30 | 0.0020  0.0000  0.0014   (80s)
        0.85  0.50      10     30 | 0.0220  0.0000  0.0046   (135s)
        0.85  0.50      20     30 | 0.0930  0.0000  0.0092   (208s)
        0.85  0.50      40     30 | 0.2840  0.0000  0.0143   (473s)
        0.85  0.50      10     50 | 0.0170  0.0000  0.0041   (161s)
        0.95  0.50       5     30 | 0.0010  0.0000  0.0010   (72s)
        0.95  0.50      10     30 | 0.0060  0.0000  0.0024   (181s)
        0.95  0.50      20     30 | 0.0360  0.0000  0.0059   (286s)
        0.95  0.50      40     30 | 0.1420  0.0000  0.0110   (503s)
        0.95  0.50      10     50 | 0.0060  0.0000  0.0024   (205s)
        0.85  0.20      10     30 | 0.0680  0.0000  0.0080   (181s)
        0.85  0.20      40     30 | 0.4720  0.0000  0.0158   (527s)
        0.95  0.20      10     30 | 0.0170  0.0000  0.0041   (151s)
        0.95  0.20      40     30 | 0.1800  0.0000  0.0121   (580s)
        0.85  0.50      10    100 | 0.0290  0.0000  0.0053   (305s)
        0.85  0.50      40    100 | 0.2720  0.0000  0.0141   (1269s)
        0.85  0.50      10     20 | 0.0000  0.0230  0.0047   (170s)
        0.85  0.50      20     10 | 0.0000  0.1690  0.0119   (289s)
        0.85  0.50      40      5 | 0.0000  0.8680  0.0107   (501s)

    total runtime 2026 s

What it shows. The rate goes with the number of slices. At 5 slices it is
0.2% or less, at 10 it is 0.6% to 2.9% on balanced labels, and at 40 it is
14% to 28%. It passes 5% at 20 slices with the 85% judge and at 40 slices
with either one. More items in each slice do not bring it down. With the
85% judge it is 28.4% at 40 slices of 30 and 27.2% at 40 slices of 100,
since the rule tests each slice at the same level and takes any that
clears it. One label four times as common as the other is worse, 6.8% at 10
slices and 47.2% at 40. Slices thinner than 30 are where the interval
itself runs short. At 40 slices of 5 items one sits below the overall
interval in 86.8% of evals, which is why a thin slice is called provisional
and never named.

Run it with::

    python examples/slice_naming_study.py
"""

from __future__ import annotations

import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import scipy

from evalaudit import judge_validation

SEED = 2711
R = 1000
B = 1000

# (accuracy, share of human labels that are 1, slices, items in each slice)
ROWS = [
    (accuracy, 0.5, slices, items)
    for accuracy in (0.85, 0.95)
    for slices, items in ((5, 30), (10, 30), (20, 30), (40, 30), (10, 50))
] + [
    # One label four times as common as the other.
    (accuracy, 0.2, slices, 30)
    for accuracy in (0.85, 0.95)
    for slices in (10, 40)
] + [
    # Larger slices, to see whether the number of items is what matters.
    (0.85, 0.5, 10, 100), (0.85, 0.5, 40, 100),
    # Thinner slices than the rule will name.
    (0.85, 0.5, 10, 20), (0.85, 0.5, 20, 10), (0.85, 0.5, 40, 5),
]


def one_row(row):
    accuracy, ones, slices, items = row
    rng = np.random.default_rng(
        [SEED, round(100 * accuracy), round(100 * ones), slices, items]
    )
    n = slices * items
    labels = np.repeat(np.arange(slices), items)
    start = time.time()
    named = thin = 0
    for _ in range(R):
        human = (rng.random(n) < ones).astype(int)
        judge = np.where(rng.random(n) < accuracy, human, 1 - human)
        result = judge_validation(
            human, judge, slices=labels, n_boot=B,
            seed=int(rng.integers(2 ** 32)),
        )
        if result.slice_is_distinguishable:
            named += 1
        elif "provisional" in result.summary():
            thin += 1
    return named, thin, time.time() - start


def main() -> None:
    print(
        f"Python {platform.python_version()}, numpy {np.__version__}, "
        f"scipy {scipy.__version__}, pandas {pd.__version__}"
    )
    print(
        f"95%, B = {B} resamples per interval, R = {R} evals per row, "
        f"seed {SEED}"
    )
    print()
    print("accuracy  ones  slices  items | named   thin    s.e.")
    print("-" * 56, flush=True)
    start = time.time()
    with ProcessPoolExecutor(max_workers=4) as pool:
        for row, (named, thin, took) in zip(ROWS, pool.map(one_row, ROWS)):
            accuracy, ones, slices, items = row
            share = (named + thin) / R
            error = (share * (1 - share) / R) ** 0.5
            print(
                f"{accuracy:>8.2f}  {ones:>4.2f}  {slices:>6}  {items:>5} | "
                f"{named / R:.4f}  {thin / R:.4f}  {error:.4f}"
                f"   ({took:.0f}s)",
                flush=True,
            )
    print()
    print(f"total runtime {time.time() - start:.0f} s")


if __name__ == "__main__":
    sys.exit(main())
