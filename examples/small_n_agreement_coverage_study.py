"""Coverage of the kappa and alpha intervals on small samples.

The coverage tests and ``coverage_validation_study.py`` run these intervals
at 100 to 150 items. Agreement studies are often far smaller than that, so
this script measures the same intervals at 10 to 120 items, where the
percentile bootstrap is known to run narrow.

Three designs, each with a population value in closed form.

Cohen's kappa and alpha with two raters share one joint distribution of two
binary ratings, rows for rater 1 and columns for rater 2::

    [[0.75, 0.05],
     [0.07, 0.13]]

Population kappa is (p_o - p_e) / (1 - p_e) with p_o = 0.88 and p_e from
the two raters' own marginals, 0.692, so kappa is 0.6104. Population alpha
is 1 - P(disagree) / (1 - sum of squared pooled marginals), which is
1 - 0.12 / 0.3078 = 0.6101. ``rater_agreement`` gets the pair as a long
frame. ``judge_validation`` gets it as human and judge labels, and its
alpha is the same estimator with the same bootstrap.

Fleiss' kappa uses three exchangeable raters. Each item's true class is 1
with probability 0.3, and each rater reports the true class with
probability 0.8 and a fair coin otherwise. A rater then says 1 with
probability 0.9 on a class-1 item and 0.1 on a class-0 item. Two raters on
one item agree with probability 0.82 whatever the class, the marginal rate
of 1 is 0.34, chance agreement is 0.34 ** 2 + 0.66 ** 2 = 0.5512, and the
population kappa is (0.82 - 0.5512) / (1 - 0.5512) = 0.5989.

Each row draws R samples of n items from its design, computes the 95%
interval with the package default of 1,000 resamples, and counts how often
it holds the population value. A sample with no interval counts as not
covering, since a reader gets no interval from it. ``no CI`` is the share
of samples with no interval, ``below`` the share where the population value
sat below the lower bound and ``above`` the share where it sat above the
upper bound. ``below`` is the side a reader leans on when the lower bound
clears a line such as 0.667. The standard error of a coverage near 0.93
from 4,000 samples is about 0.004.

Seeds were fixed before the first run. Rerun the script and you get the
same table.

Recorded output, the run used for the 0.7.0 release. The time after each
row is wall-clock time with other work running on the machine.

    Python 3.13.14, numpy 2.5.2, scipy 1.18.1, pandas 3.0.5
    nominal 95%, B = 1000 resamples per interval
    targets: Cohen 0.6104, alpha 0.6101, Fleiss 0.5989

    method            n     R  seed | coverage  s.e.  no CI  below  above | coverage with a CI
    ---------------------------------------------------------------------------------------------
    cohens_kappa       10  4000  2601 | 0.4248 0.0078 0.4555 0.0730 0.0467 | 0.7801   (2.5s)
    cohens_kappa       20  4000  2601 | 0.8125 0.0062 0.0890 0.0545 0.0440 | 0.8919   (3.1s)
    cohens_kappa       30  4000  2601 | 0.9048 0.0046 0.0123 0.0510 0.0320 | 0.9160   (3.5s)
    cohens_kappa       40  4000  2601 | 0.9253 0.0042 0.0008 0.0423 0.0318 | 0.9259   (4.3s)
    cohens_kappa       60  4000  2601 | 0.9397 0.0038 0.0000 0.0362 0.0240 | 0.9397   (4.6s)
    cohens_kappa       80  4000  2601 | 0.9365 0.0039 0.0000 0.0325 0.0310 | 0.9365   (8.2s)
    cohens_kappa      120  4000  2601 | 0.9390 0.0038 0.0000 0.0343 0.0267 | 0.9390   (53.4s)
    rater_agreement    10  4000  2602 | 0.4215 0.0078 0.4525 0.0678 0.0583 | 0.7699   (52.4s)
    rater_agreement    20  4000  2602 | 0.8087 0.0062 0.0910 0.0558 0.0445 | 0.8897   (57.4s)
    rater_agreement    30  4000  2602 | 0.9040 0.0047 0.0112 0.0525 0.0323 | 0.9143   (31.4s)
    rater_agreement    40  4000  2602 | 0.9287 0.0041 0.0010 0.0437 0.0265 | 0.9297   (33.4s)
    rater_agreement    60  4000  2602 | 0.9335 0.0039 0.0000 0.0428 0.0238 | 0.9335   (31.3s)
    rater_agreement    80  4000  2602 | 0.9423 0.0037 0.0000 0.0320 0.0257 | 0.9423   (43.3s)
    rater_agreement   120  4000  2602 | 0.9423 0.0037 0.0000 0.0305 0.0272 | 0.9423   (62.9s)
    judge_validation   20  4000  2604 | 0.8150 0.0061 0.0887 0.0570 0.0393 | 0.8944   (28.8s)
    judge_validation   40  4000  2604 | 0.9297 0.0040 0.0013 0.0403 0.0288 | 0.9309   (27.9s)
    fleiss_kappa       10  4000  2603 | 0.8333 0.0059 0.0470 0.0285 0.0912 | 0.8743   (14.5s)
    fleiss_kappa       15  4000  2603 | 0.9095 0.0045 0.0060 0.0338 0.0508 | 0.9150   (18.2s)
    fleiss_kappa       20  4000  2603 | 0.9225 0.0042 0.0003 0.0325 0.0447 | 0.9227   (21.0s)
    fleiss_kappa       30  4000  2603 | 0.9427 0.0037 0.0000 0.0267 0.0305 | 0.9427   (32.2s)
    fleiss_kappa       40  4000  2603 | 0.9373 0.0038 0.0000 0.0257 0.0370 | 0.9373   (33.7s)
    fleiss_kappa       60  4000  2603 | 0.9435 0.0037 0.0000 0.0262 0.0302 | 0.9435   (36.6s)
    fleiss_kappa      100  4000  2603 | 0.9450 0.0036 0.0000 0.0262 0.0288 | 0.9450   (35.6s)

    total runtime 640 s

What it shows. Cohen's kappa and alpha with two raters behave alike, since
they correct for chance the same way. Both cover about 94% from 60 items
up, 93% at 40, 90% at 30 and 81% at 20. At 20 items about 9% of samples
have no interval, mostly because more than a tenth of the resamples put
every rating in one category, and the population value sits under the
lower bound in 5.5% of samples, where a correct 95% interval puts 2.5%.
At 10 items nearly half the samples have no interval, and those that do
cover 77% to 78%. judge_validation's alpha matches rater_agreement's at
both sizes run. Fleiss' kappa with three raters holds up better, 94% from
30 items up and 92% at 20, and its misses at small n fall mostly above
the upper bound. The bias in the alpha and Cohen rows is on the side a
reader relies on when a lower bound clears a line, so a lower bound from
fewer than about 40 items reads as more reassuring than the data support.

Run it with::

    python examples/small_n_agreement_coverage_study.py
"""

from __future__ import annotations

import platform
import sys
import time

import numpy as np
import pandas as pd
import scipy

from evalaudit import cohens_kappa, fleiss_kappa, judge_validation, rater_agreement

JOINT = np.array([[0.75, 0.05], [0.07, 0.13]])
SIZES = (10, 20, 30, 40, 60, 80, 120)
R = 4000
B = 1000

SEEDS = {
    "cohen": 2601,
    "alpha": 2602,
    "fleiss": 2603,
    "judge": 2604,
}


def population_kappa(joint: np.ndarray) -> float:
    observed = float(np.trace(joint))
    expected = float(joint.sum(axis=1) @ joint.sum(axis=0))
    return (observed - expected) / (1 - expected)


def population_alpha(joint: np.ndarray) -> float:
    pooled = (joint.sum(axis=1) + joint.sum(axis=0)) / 2
    disagree = 1 - float(np.trace(joint))
    return 1 - disagree / (1 - float((pooled ** 2).sum()))


def population_fleiss(base: float, accurate: float) -> float:
    says_one = {1: accurate + (1 - accurate) / 2, 0: (1 - accurate) / 2}
    agree = says_one[1] ** 2 + (1 - says_one[1]) ** 2
    marginal = base * says_one[1] + (1 - base) * says_one[0]
    chance = marginal ** 2 + (1 - marginal) ** 2
    return (agree - chance) / (1 - chance)


def draw_pair(rng, n):
    cells = rng.choice(JOINT.size, size=n, p=JOINT.ravel())
    return cells // 2, cells % 2


def draw_three(rng, n, base=0.3, accurate=0.8):
    truth = (rng.random(n) < base).astype(int)
    keep = rng.random((n, 3)) < accurate
    coin = (rng.random((n, 3)) < 0.5).astype(int)
    return np.where(keep, truth[:, None], coin)


def long_pair(a, b) -> pd.DataFrame:
    n = len(a)
    return pd.DataFrame({
        "item_id": np.r_[np.arange(n), np.arange(n)],
        "rater_id": ["a"] * n + ["b"] * n,
        "rating": np.r_[a, b],
    })


def long_three(matrix) -> pd.DataFrame:
    n = matrix.shape[0]
    return pd.DataFrame({
        "item_id": np.repeat(np.arange(n), 3),
        "rater_id": np.tile(["a", "b", "c"], n),
        "rating": matrix.ravel(),
    })


def run(name, seed, sizes, target, one_interval):
    rows = []
    for n in sizes:
        rng = np.random.default_rng([seed, n])
        start = time.time()
        covered = none = below = above = 0
        for _ in range(R):
            low, high = one_interval(rng, n, int(rng.integers(2 ** 32)))
            if not (low == low and high == high):
                none += 1
            elif target < low:
                below += 1
            elif target > high:
                above += 1
            else:
                covered += 1
        coverage = covered / R
        with_ci = covered / (R - none) if R > none else float("nan")
        se = (coverage * (1 - coverage) / R) ** 0.5
        rows.append((name, n, seed, coverage, se, none / R, below / R,
                     above / R, with_ci, time.time() - start))
        print(
            f"{name:<16} {n:>4} {R:>5} {seed:>5} | {coverage:.4f} {se:.4f} "
            f"{none / R:.4f} {below / R:.4f} {above / R:.4f} | {with_ci:.4f}"
            f"   ({time.time() - start:.1f}s)",
            flush=True,
        )
    return rows


def cohen(rng, n, seed):
    a, b = draw_pair(rng, n)
    r = cohens_kappa(a, b, n_boot=B, seed=seed)
    return r.ci_low, r.ci_high


def alpha(rng, n, seed):
    a, b = draw_pair(rng, n)
    r = rater_agreement(long_pair(a, b), n_boot=B, seed=seed)
    return r.ci_low, r.ci_high


def judge(rng, n, seed):
    a, b = draw_pair(rng, n)
    r = judge_validation(a, b, n_boot=B, seed=seed)
    return r.ci_low, r.ci_high


def fleiss(rng, n, seed):
    r = fleiss_kappa(long_three(draw_three(rng, n)), n_boot=B, seed=seed)
    return r.ci_low, r.ci_high


def main() -> None:
    print(
        f"Python {platform.python_version()}, numpy {np.__version__}, "
        f"scipy {scipy.__version__}, pandas {pd.__version__}"
    )
    print(f"nominal 95%, B = {B} resamples per interval")
    kappa = population_kappa(JOINT)
    alpha_target = population_alpha(JOINT)
    fleiss_target = population_fleiss(0.3, 0.8)
    print(
        f"targets: Cohen {kappa:.4f}, alpha {alpha_target:.4f}, "
        f"Fleiss {fleiss_target:.4f}"
    )
    print()
    print(
        "method            n     R  seed | coverage  s.e.  no CI  below  "
        "above | coverage with a CI"
    )
    print("-" * 93)
    start = time.time()
    run("cohens_kappa", SEEDS["cohen"], SIZES, kappa, cohen)
    run("rater_agreement", SEEDS["alpha"], SIZES, alpha_target, alpha)
    run("judge_validation", SEEDS["judge"], (20, 40), alpha_target, judge)
    run("fleiss_kappa", SEEDS["fleiss"], (10, 15, 20, 30, 40, 60, 100),
        fleiss_target, fleiss)
    print()
    print(f"total runtime {time.time() - start:.0f} s")


if __name__ == "__main__":
    sys.exit(main())
