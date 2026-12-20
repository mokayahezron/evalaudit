"""How the percentile bootstraps behave on small samples.

The first table asks how often a comparison clears zero when there is no
difference. The second asks how often the interval on one system's mean
holds the true mean.

``compare_paired(method="bootstrap")`` and
``compare_independent(method="bootstrap")`` refuse samples on which no test
of the difference could reject at the level asked for. Paired, the
minimum is the first count m of items that differ with 2 ** (1 - m) below
1 - confidence, which is 6 at 95%. Independent, the groups need
2 / C(n_a + n_b, n_a) below 1 - confidence, and the smallest that pass at
95% are 4 and 4, 3 and 5, and 2 and 8. The minimum is necessary. It does
not make a small sample accurate. The first table gives the share of samples
with no difference at all whose interval still excludes zero, at sizes the
minimums refuse and at sizes they accept. The compare_paired and
compare_independent docstrings quote these figures.

``score_ci(method="bootstrap")`` takes 2 scores or more. A percentile
interval on few scores runs too narrow, and on 2 or 3 it can only run from
the smallest score to the largest. The second table gives the share of
samples whose 95% interval holds the true mean. The score_ci docstring
quotes these figures, and its summary says the interval runs narrow below
20 scores.

The design of the first table. Every sample has no difference. A paired
sample is m items whose scores under A and under B are independent standard
normals, so all m items differ. An independent sample is two groups of
standard normals. Each sample gets a percentile bootstrap with 2,000
resamples, and the table counts the samples whose interval lies wholly on
one side of zero. The nominal rate is 1 minus the confidence. Each setting
starts a fresh generator from SEED, and each trial draws the scores and then
the seed for its bootstrap from it, so a rerun gives the same table.

evalaudit refuses the sizes below its minimums, so the script carries its
own copy of the two bootstraps. The copy draws the same index matrix from
the same generator and takes the same percentiles. On every accepted
sample the script runs evalaudit too and checks that the two give the same
bounds, so the refused rows come from the same procedure as the accepted
ones. The "evalaudit" column says whether evalaudit accepts the size.

The design of the second table. A sample is n standard normal scores, or n
exponential scores with a mean of 1, which are skewed. Each gets score_ci
itself with 2,000 resamples, and the seeds work the same way.

Monte Carlo error. Each rate is a share of 4,000 samples, so it carries
binomial error. The table gives its standard error and the exact
Clopper-Pearson 95% interval on it.

The verdict on comparisons. The rate falls as the sample grows, and the
minimums sit on that curve with no step at them. At 95% a paired interval
on 2 items that differ excluded zero on 49.6% of null samples, on 5 items
16.3%, on the minimum of 6 items 13.6%, on 10 items 10.3% and on 20 items
7.0%, against a nominal 5%. Independent groups of 2 and 7, which are refused, excluded
it on 24.4%, and groups of 2 and 8, which are accepted, on 23.9%. Groups
of 4 and 4 gave 14.4%, 3 and 5 gave 16.4%, 5 and 5 gave 12.8% and 10 and
10 gave 8.8%. At 90% the paired minimum of 5 gave 21.4% against a nominal
10%, and at 99% the minimum of 8 gave 5.5% against 1%. So a sample the
minimum accepts still clears zero far more often than its level says,
most of all when one group is tiny. The minimum only refuses samples on
which no test could reject.

The verdict on one score. Coverage climbs toward 95% from below. On normal
scores it was 49.2% at 2 scores, 85.4% at 6, 89.4% at 10, 92.1% at 20 and
93.5% at 50. On exponential scores it was 46.2%, 81.5%, 85.9%, 89.8% and
93.0%. At 2 and 3 scores the exact figures follow from arithmetic. The
interval misses only when every score falls on one side of the mean, so it
covers 50% and 75% on normal scores, and 46.5% and 69.8% on exponential
ones.

Recorded output:

    Python 3.13.14, numpy 2.5.2, scipy 1.18.1, pandas 3.0.5, evalaudit 0.7.0
    seed 7 for every setting, 4000 samples per setting, 2000 resamples per interval, no difference in any sample

         design level   sizes evalaudit | excluded   rate   s.e.   95% CI on the rate
    ---------------------------------------------------------------------------------
         paired   95%       2   refuses |     1983  49.6%   0.8%    48.0% to 51.1%
         paired   95%       3   refuses |     1005  25.1%   0.7%    23.8% to 26.5%
         paired   95%       4   refuses |      802  20.1%   0.6%    18.8% to 21.3%
         paired   95%       5   refuses |      653  16.3%   0.6%    15.2% to 17.5%
         paired   95%       6   accepts |      543  13.6%   0.5%    12.5% to 14.7%
         paired   95%       7   accepts |      496  12.4%   0.5%    11.4% to 13.5%
         paired   95%       8   accepts |      463  11.6%   0.5%    10.6% to 12.6%
         paired   95%      10   accepts |      414  10.3%   0.5%     9.4% to 11.3%
         paired   95%      12   accepts |      382   9.6%   0.5%     8.7% to 10.5%
         paired   95%      15   accepts |      307   7.7%   0.4%     6.9% to 8.5%
         paired   95%      20   accepts |      280   7.0%   0.4%     6.2% to 7.8%
         paired   90%       4   refuses |      989  24.7%   0.7%    23.4% to 26.1%
         paired   90%       5   accepts |      856  21.4%   0.6%    20.1% to 22.7%
         paired   99%       7   refuses |      250   6.2%   0.4%     5.5% to 7.0%
         paired   99%       8   accepts |      220   5.5%   0.4%     4.8% to 6.3%
    independent   95%     2+2   refuses |     1350  33.8%   0.7%    32.3% to 35.2%
    independent   95%     3+3   refuses |      806  20.2%   0.6%    18.9% to 21.4%
    independent   95%     3+4   refuses |      695  17.4%   0.6%    16.2% to 18.6%
    independent   95%     2+7   refuses |      977  24.4%   0.7%    23.1% to 25.8%
    independent   95%     4+4   accepts |      577  14.4%   0.6%    13.3% to 15.6%
    independent   95%     3+5   accepts |      654  16.4%   0.6%    15.2% to 17.5%
    independent   95%     2+8   accepts |      956  23.9%   0.7%    22.6% to 25.3%
    independent   95%     5+5   accepts |      511  12.8%   0.5%    11.8% to 13.8%
    independent   95%    3+10   accepts |      635  15.9%   0.6%    14.8% to 17.0%
    independent   95%   10+10   accepts |      351   8.8%   0.4%     7.9% to 9.7%
    independent   90%     3+3   refuses |      989  24.7%   0.7%    23.4% to 26.1%
    independent   90%     3+4   accepts |      914  22.9%   0.7%    21.6% to 24.2%

    score_ci, the 95% bootstrap interval on the mean of one system's scores

         scores   n | covered   rate   s.e.   95% CI on the rate
    ------------------------------------------------------------
         normal   2 |    1969  49.2%   0.8%    47.7% to 50.8%
         normal   3 |    3022  75.5%   0.7%    74.2% to 76.9%
         normal   4 |    3219  80.5%   0.6%    79.2% to 81.7%
         normal   5 |    3333  83.3%   0.6%    82.1% to 84.5%
         normal   6 |    3417  85.4%   0.6%    84.3% to 86.5%
         normal  10 |    3575  89.4%   0.5%    88.4% to 90.3%
         normal  20 |    3685  92.1%   0.4%    91.2% to 92.9%
         normal  50 |    3739  93.5%   0.4%    92.7% to 94.2%
    exponential   2 |    1846  46.2%   0.8%    44.6% to 47.7%
    exponential   3 |    2811  70.3%   0.7%    68.8% to 71.7%
    exponential   4 |    2989  74.7%   0.7%    73.3% to 76.1%
    exponential   5 |    3144  78.6%   0.6%    77.3% to 79.9%
    exponential   6 |    3260  81.5%   0.6%    80.3% to 82.7%
    exponential  10 |    3437  85.9%   0.5%    84.8% to 87.0%
    exponential  20 |    3592  89.8%   0.5%    88.8% to 90.7%
    exponential  50 |    3722  93.0%   0.4%    92.2% to 93.8%

It takes about four minutes.

Run it with::

    python examples/small_sample_bootstrap_study.py
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import scipy
from scipy import stats

import evalaudit
from evalaudit import (
    InsufficientDataError,
    compare_independent,
    compare_paired,
    score_ci,
)

SEED = 7
REPLICATES = 4000
N_BOOT = 2000

# (level, items that differ)
PAIRED = [
    (0.95, 2), (0.95, 3), (0.95, 4), (0.95, 5), (0.95, 6), (0.95, 7),
    (0.95, 8), (0.95, 10), (0.95, 12), (0.95, 15), (0.95, 20),
    (0.90, 4), (0.90, 5),
    (0.99, 7), (0.99, 8),
]

# (level, items in group A, items in group B)
INDEPENDENT = [
    (0.95, 2, 2), (0.95, 3, 3), (0.95, 3, 4), (0.95, 2, 7),
    (0.95, 4, 4), (0.95, 3, 5), (0.95, 2, 8), (0.95, 5, 5),
    (0.95, 3, 10), (0.95, 10, 10),
    (0.90, 3, 3), (0.90, 3, 4),
]

# Scores in one system, for the interval on its mean.
SCORES = [2, 3, 4, 5, 6, 10, 20, 50]

# The shape of the scores, how to draw n of them, and their true mean.
SHAPES = [
    ("normal", lambda rng, n: rng.normal(size=n), 0.0),
    ("exponential", lambda rng, n: rng.exponential(size=n), 1.0),
]


def resample_means(values: np.ndarray, rng) -> np.ndarray:
    """The mean of each resample, drawn as evalaudit draws them."""
    idx = rng.integers(0, values.size, size=(N_BOOT, values.size))
    return values[idx].mean(axis=1)


def percentile_interval(boot: np.ndarray, confidence: float):
    alpha = 1 - confidence
    return (
        float(np.percentile(boot, 100 * alpha / 2)),
        float(np.percentile(boot, 100 * (1 - alpha / 2))),
    )


def paired_copy(a, b, confidence, seed):
    rng = np.random.default_rng(seed)
    return percentile_interval(resample_means(a - b, rng), confidence)


def independent_copy(a, b, confidence, seed):
    rng = np.random.default_rng(seed)
    means_a = resample_means(a, rng)
    return percentile_interval(means_a - resample_means(b, rng), confidence)


def accepts(call) -> bool:
    """Whether evalaudit accepts this size, asked on the first sample."""
    try:
        call()
    except InsufficientDataError:
        return False
    return True


def run(draw, copy, evalaudit_call, confidence):
    """Samples whose interval excludes zero, out of REPLICATES."""
    rng = np.random.default_rng(SEED)
    excluded = 0
    accepted = None
    for _ in range(REPLICATES):
        a, b = draw(rng)
        seed = int(rng.integers(1_000_000))
        low, high = copy(a, b, confidence, seed)
        if accepted is None:
            accepted = accepts(lambda: evalaudit_call(a, b, confidence, seed))
        if accepted:
            r = evalaudit_call(a, b, confidence, seed)
            if (r.ci_low, r.ci_high) != (low, high):
                raise AssertionError("the copy and evalaudit disagree")
        excluded += bool(low > 0 or high < 0)
    return excluded, accepted


def row(design, confidence, sizes, accepted, excluded):
    rate = excluded / REPLICATES
    se = (rate * (1 - rate) / REPLICATES) ** 0.5
    ci = stats.binomtest(excluded, REPLICATES).proportion_ci(
        confidence_level=0.95, method="exact"
    )
    print(
        f"{design:>11} {confidence:>5.0%} {sizes:>7} "
        f"{'accepts' if accepted else 'refuses':>9} | {excluded:>8} "
        f"{rate:>6.1%} {se:>6.1%}   {ci.low:>6.1%} to {ci.high:.1%}"
    )


def covered_means(draw, n, mean) -> int:
    """Samples of n whose 95% score_ci interval holds the true mean."""
    rng = np.random.default_rng(SEED)
    covered = 0
    for _ in range(REPLICATES):
        scores = draw(rng, n)
        seed = int(rng.integers(1_000_000))
        r = score_ci(
            scores, method="bootstrap", confidence=0.95, n_boot=N_BOOT, seed=seed
        )
        covered += bool(r.ci_low <= mean <= r.ci_high)
    return covered


def score_table() -> None:
    print("score_ci, the 95% bootstrap interval on the mean of one system's scores")
    print()
    header = (
        f"{'scores':>11} {'n':>3} | {'covered':>7} {'rate':>6} {'s.e.':>6}   "
        f"95% CI on the rate"
    )
    print(header)
    print("-" * len(header))
    for shape, draw, mean in SHAPES:
        for n in SCORES:
            covered = covered_means(draw, n, mean)
            rate = covered / REPLICATES
            se = (rate * (1 - rate) / REPLICATES) ** 0.5
            ci = stats.binomtest(covered, REPLICATES).proportion_ci(
                confidence_level=0.95, method="exact"
            )
            print(
                f"{shape:>11} {n:>3} | {covered:>7} {rate:>6.1%} {se:>6.1%}   "
                f"{ci.low:>6.1%} to {ci.high:.1%}"
            )


def main() -> None:
    print(
        f"Python {sys.version.split()[0]}, numpy {np.__version__}, scipy "
        f"{scipy.__version__}, pandas {pd.__version__}, evalaudit "
        f"{evalaudit.__version__}"
    )
    print(
        f"seed {SEED} for every setting, {REPLICATES} samples per setting, "
        f"{N_BOOT} resamples per interval, no difference in any sample"
    )
    print()
    header = (
        f"{'design':>11} {'level':>5} {'sizes':>7} {'evalaudit':>9} | "
        f"{'excluded':>8} {'rate':>6} {'s.e.':>6}   95% CI on the rate"
    )
    print(header)
    print("-" * len(header))
    for confidence, m in PAIRED:
        excluded, accepted = run(
            lambda rng, m=m: (rng.normal(size=m), rng.normal(size=m)),
            paired_copy,
            lambda a, b, c, s: compare_paired(
                a, b, method="bootstrap", confidence=c, n_boot=N_BOOT, seed=s
            ),
            confidence,
        )
        row("paired", confidence, str(m), accepted, excluded)
    for confidence, n_a, n_b in INDEPENDENT:
        excluded, accepted = run(
            lambda rng, n_a=n_a, n_b=n_b: (
                rng.normal(size=n_a), rng.normal(size=n_b)
            ),
            independent_copy,
            lambda a, b, c, s: compare_independent(
                a, b, method="bootstrap", confidence=c, n_boot=N_BOOT, seed=s
            ),
            confidence,
        )
        row("independent", confidence, f"{n_a}+{n_b}", accepted, excluded)
    print()
    score_table()


if __name__ == "__main__":
    main()
