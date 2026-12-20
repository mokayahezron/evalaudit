"""How much power the shipped McNemar test has where Connor's formula says 80%.

It also looks at a few other powers and levels, and at the smallest sizes.

``detectable_effect`` and ``min_sample_size`` size a paired design with
Connor's normal approximation for McNemar's test. compare_paired runs a
more conservative test, the exact binomial below 25 discordant pairs and
the continuity-corrected chi-square from 25. So at the difference the
formula reports, the shipped test can have a little less power than was
asked for, or at some settings more. This script works out how much,
exactly, and the ``detectable_effect`` docstring quotes its figures.

The method. Take n pairs, a discordance rate pi and Connor's detectable
difference d for 80% power at a 5% level. The number of discordant pairs D
is binomial(n, pi). Given D, the pairs that favour A number
binomial(D, q) with q = (pi + d) / (2 pi). The power is the sum, over every
D and every split of it, of the chance of that table times whether the
shipped rule rejects at p below 0.05. Tables whose chance of D is below
1e-15 are left out, which moves no figure here in the fourth decimal.
Nothing is simulated, so the figures carry no Monte Carlo error.

Connor's difference is solved here from the published formula,
n = (z sqrt(pi) + z_beta sqrt(pi - d^2))^2 / d^2, with brentq, and the
script checks that ``detectable_effect`` gives the same number. The rule is
written out here too, and the script checks it against compare_paired's
p-value on every table with 1 to 60 discordant pairs.

The verdict. At a 30% discordance rate the shipped test reaches 0.757 at
100 pairs, 0.770 at 220, 0.779 at 500, 0.784 at 1,000 and 0.789 at 2,000,
where the formula promises 0.800. Across those sizes the shortfall falls
from 4.3 points to 1.1 as the eval grows. It does not fall at every size
between them, since 200 pairs reach 0.7705 and 220 reach 0.7696. Below 100
pairs it has no steady trend. It is 4.0 points at 24 pairs, the fewest at
which a 30% rate puts the difference in reach, 2.8 at 30, 3.5 at 50, 3.7
at 70 and 4.3 at 100. The test rejects on whole counts of discordant
pairs, and below 25 of them it is the exact binomial, whose p-values move
in coarse steps, so its power does not change smoothly with the size of
the eval. At 500 pairs the power is 0.770 at a 10% rate and 0.783 at a 50%
rate. The last two rows are the settings tests/test_power.py simulates
with 200,000 draws each. There the exact shortfall is 0.0166 and 0.0154,
and the simulated one was 0.0160 and 0.0163.

In every row of the first table the shipped test falls short of 0.800. A
sweep at the same power and level covers 3,929 settings, with 12 to 2,000
pairs and rates from 2% to 90%. The shipped test falls short at every one,
with a power from 0.706 to 0.795. So the reported difference is a floor at
those settings. At a rate of 100% every pair is discordant and the count
does not vary, and the shipped test goes over 0.800 at a few sizes.

That does not carry over to every power and level. In the second table the
shipped test meets or beats the power asked for in several rows. At 90%
power and a 5% level, 50 pairs at a 20% rate have 0.936. There the
reported difference is an approximation that can err either way. In this
table the shipped test falls short in six rows and goes over in four.

The third table sizes large differences with min_sample_size at 80% power
and a 5% level. The formula alone asks for 4 or 5 pairs in the first three
rows. The exact test cannot reject on fewer than 6 discordant pairs, since
5 all one way give p of 0.0625, so min_sample_size returns at least 6.
Below about a dozen pairs the power at the size returned can be far from
80% either way. It is 0.531 for a 90-point difference at a 90% rate and
0.997 for a 99.9-point difference at a rate of 100%.

Recorded output:

    Python 3.13.14, numpy 2.5.2, scipy 1.18.1, evalaudit 0.7.0
    The rule here matches compare_paired's p-value on every table with 1 to 60 discordant pairs.
    Connor's difference for 80% power at a 5% level, and the shipped test's exact power there

     pairs  rate | difference exact power shortfall
    -----------------------------------------------
        24   0.3 |     0.2981      0.7600    0.0400
        30   0.3 |     0.2693      0.7723    0.0277
        50   0.3 |     0.2119      0.7648    0.0352
        70   0.3 |     0.1803      0.7630    0.0370
       100   0.3 |     0.1516      0.7573    0.0427
       200   0.3 |     0.1079      0.7705    0.0295
       220   0.3 |     0.1029      0.7696    0.0304
       500   0.3 |     0.0685      0.7790    0.0210
      1000   0.3 |     0.0485      0.7843    0.0157
      2000   0.3 |     0.0343      0.7891    0.0109
       500   0.1 |     0.0395      0.7702    0.0298
       500   0.5 |     0.0884      0.7834    0.0166
       800   0.3 |     0.0542      0.7834    0.0166
      1500   0.2 |     0.0323      0.7846    0.0154

    Sweep of 12 to 2000 pairs at rates from 2% to 90%. The shipped test falls short of 80%
    at 3929 of 3929 settings, with a power from 0.7063 to 0.7953.

    Other powers and levels

     pairs  rate  power  level | difference exact power shortfall
    -------------------------------------------------------------
        50   0.2    0.9   0.05 |     0.1967      0.9359   -0.0359
       100   0.3    0.9   0.05 |     0.1739      0.8793    0.0207
       500   0.3    0.9   0.05 |     0.0791      0.8877    0.0123
        40   0.3    0.8   0.01 |     0.2853      0.8461   -0.0461
       100   0.3    0.8   0.01 |     0.1845      0.7667    0.0333
       500   0.3    0.8   0.01 |     0.0835      0.7811    0.0189
        70   0.2    0.9   0.01 |     0.1990      0.9748   -0.0748
       500   0.3    0.9   0.01 |     0.0940      0.8896    0.0104
       100   0.3    0.5   0.05 |     0.1074      0.4272    0.0728
        17   1.0    0.8   0.05 |     0.6333      0.8123   -0.0123

    Sizes from min_sample_size for 80% power at a 5% level, and the shipped test's exact power at them

    difference  rate |  pairs exact power
    -------------------------------------
         0.999   1.0 |      6      0.9970
          0.97   1.0 |      6      0.9133
          0.95  0.95 |      6      0.7351
           0.9   0.9 |      6      0.5314
           0.8   0.8 |      7      0.5767
           0.7   0.7 |      9      0.7297
           0.6   0.6 |     11      0.7535
           0.5   0.5 |     14      0.7880
           0.4   0.4 |     18      0.7912
           0.3   0.3 |     24      0.7712

It takes about a minute.

Run it with::

    python examples/mcnemar_power_study.py
"""

from __future__ import annotations

import sys
from functools import lru_cache

import numpy as np
import scipy
from scipy import optimize, stats

import evalaudit
from evalaudit import compare_paired, detectable_effect, min_sample_size

ALPHA = 0.05
POWER = 0.8
EXACT_BELOW = 25
SMALLEST_WEIGHT = 1e-15

# (pairs, discordance rate)
SETTINGS = [
    (24, 0.3), (30, 0.3), (50, 0.3), (70, 0.3),
    (100, 0.3), (200, 0.3), (220, 0.3), (500, 0.3), (1000, 0.3), (2000, 0.3),
    (500, 0.1), (500, 0.5),
    (800, 0.3), (1500, 0.2),
]
# (pairs, discordance rate, power, level)
OTHER_SETTINGS = [
    (50, 0.2, 0.9, 0.05), (100, 0.3, 0.9, 0.05), (500, 0.3, 0.9, 0.05),
    (40, 0.3, 0.8, 0.01), (100, 0.3, 0.8, 0.01), (500, 0.3, 0.8, 0.01),
    (70, 0.2, 0.9, 0.01), (500, 0.3, 0.9, 0.01),
    (100, 0.3, 0.5, 0.05), (17, 1.0, 0.8, 0.05),
]
# (difference, discordance rate), sized at 80% power and a 5% level
LARGE_DIFFERENCES = [
    (0.999, 1.0), (0.97, 1.0), (0.95, 0.95), (0.9, 0.9), (0.8, 0.8),
    (0.7, 0.7), (0.6, 0.6), (0.5, 0.5), (0.4, 0.4), (0.3, 0.3),
]
SWEEP_PAIRS = [*range(12, 101), *range(105, 501, 5), *range(525, 2001, 25)]
SWEEP_RATES = [0.02] + [k / 20 for k in range(1, 19)]


def connor_size(
    d: float, pi: float, power: float = POWER, alpha: float = ALPHA
) -> float:
    z, z_beta = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    spread = np.sqrt(max(pi - d * d, 0.0))
    return (z * np.sqrt(pi) + z_beta * spread) ** 2 / d**2


def connor_difference(
    n: int, pi: float, power: float = POWER, alpha: float = ALPHA
) -> float:
    return optimize.brentq(
        lambda d: connor_size(d, pi, power, alpha) - n, 1e-9, pi - 1e-12,
        xtol=1e-15,
    )


def p_values(discordant: int) -> np.ndarray:
    """The shipped rule's p-value for every split of the discordant pairs."""
    b = np.arange(discordant + 1)
    if discordant < EXACT_BELOW:
        smaller = np.minimum(b, discordant - b)
        return np.minimum(2 * stats.binom.cdf(smaller, discordant, 0.5), 1.0)
    statistic = (np.abs(2 * b - discordant) - 1.0) ** 2 / discordant
    return stats.chi2.sf(statistic, 1)


@lru_cache(maxsize=None)
def largest_rejected(discordant: int, alpha: float) -> int:
    """The largest smaller count that still rejects, or -1 for none.

    The p-value rises as a split gets more even, so a split rejects exactly
    when its smaller count is at most this.
    """
    rejects = p_values(discordant)[: discordant // 2 + 1] < alpha
    return int(np.count_nonzero(rejects)) - 1


def exact_power(n: int, pi: float, d: float, alpha: float = ALPHA) -> float:
    counts = np.arange(1, n + 1)
    weights = stats.binom.pmf(counts, n, pi)
    counts, weights = counts[weights >= SMALLEST_WEIGHT], weights[
        weights >= SMALLEST_WEIGHT
    ]
    most = np.array([largest_rejected(int(c), alpha) for c in counts])
    counts, weights, most = (x[most >= 0] for x in (counts, weights, most))
    q = min((pi + d) / (2 * pi), 1.0)
    rejected = stats.binom.cdf(most, counts, q) + stats.binom.sf(
        counts - most - 1, counts, q
    )
    return float((weights * rejected).sum())


def check_rule_against_compare_paired(most: int = 60) -> None:
    """The rule written out here gives compare_paired's p-value."""
    for discordant in range(1, most + 1):
        mine = p_values(discordant)
        for a_only in range(discordant + 1):
            b_only = discordant - a_only
            a = np.r_[np.ones(a_only), np.zeros(b_only), 1.0, 0.0]
            b = np.r_[np.zeros(a_only), np.ones(b_only), 1.0, 0.0]
            shipped = compare_paired(a, b, method="mcnemar").p_value
            if abs(shipped - mine[a_only]) > 1e-12:
                raise AssertionError(
                    f"rule differs at {a_only} of {discordant} discordant pairs"
                )


def sweep_line() -> str:
    """The range of exact power over the sweep, at the default settings."""
    powers = []
    for pi in SWEEP_RATES:
        for n in SWEEP_PAIRS:
            result = detectable_effect(n, discordance_rate=pi)
            if result.attainable:
                powers.append(exact_power(n, pi, result.difference))
    short = sum(power < POWER for power in powers)
    return (
        f"Sweep of {SWEEP_PAIRS[0]} to {SWEEP_PAIRS[-1]} pairs at rates from "
        f"{SWEEP_RATES[0]:.0%} to {SWEEP_RATES[-1]:.0%}. The shipped test "
        f"falls short of {POWER:.0%}\nat {short} of {len(powers)} settings, "
        f"with a power from {min(powers):.4f} to {max(powers):.4f}."
    )


def main() -> None:
    print(
        f"Python {sys.version.split()[0]}, numpy {np.__version__}, scipy "
        f"{scipy.__version__}, evalaudit {evalaudit.__version__}"
    )
    check_rule_against_compare_paired()
    print(
        "The rule here matches compare_paired's p-value on every table with "
        "1 to 60 discordant pairs."
    )
    print(
        f"Connor's difference for {POWER:.0%} power at a {ALPHA:.0%} level, "
        f"and the shipped test's exact power there"
    )
    print()
    header = (
        f"{'pairs':>6} {'rate':>5} | {'difference':>10} {'exact power':>11} "
        f"{'shortfall':>9}"
    )
    print(header)
    print("-" * len(header))
    for n, pi in SETTINGS:
        d = connor_difference(n, pi)
        reported = detectable_effect(n, discordance_rate=pi).difference
        if abs(reported - d) > 1e-9 * d:
            raise AssertionError(f"detectable_effect differs at n={n}, pi={pi}")
        power = exact_power(n, pi, d)
        print(
            f"{n:>6} {pi:>5.1f} | {d:>10.4f} {power:>11.4f} "
            f"{POWER - power:>9.4f}"
        )
    print()
    print(sweep_line())
    print()
    print("Other powers and levels")
    print()
    header = (
        f"{'pairs':>6} {'rate':>5} {'power':>6} {'level':>6} | "
        f"{'difference':>10} {'exact power':>11} {'shortfall':>9}"
    )
    print(header)
    print("-" * len(header))
    for n, pi, wanted, alpha in OTHER_SETTINGS:
        d = connor_difference(n, pi, wanted, alpha)
        reported = detectable_effect(
            n, discordance_rate=pi, power=wanted, alpha=alpha
        ).difference
        if abs(reported - d) > 1e-9 * d:
            raise AssertionError(f"detectable_effect differs at n={n}, pi={pi}")
        power = exact_power(n, pi, d, alpha)
        print(
            f"{n:>6} {pi:>5.1f} {wanted:>6} {alpha:>6} | {d:>10.4f} "
            f"{power:>11.4f} {wanted - power:>9.4f}"
        )
    print()
    print(
        f"Sizes from min_sample_size for {POWER:.0%} power at a {ALPHA:.0%} "
        f"level, and the shipped test's exact power at them"
    )
    print()
    header = f"{'difference':>10} {'rate':>5} | {'pairs':>6} {'exact power':>11}"
    print(header)
    print("-" * len(header))
    for d, pi in LARGE_DIFFERENCES:
        n = min_sample_size(d, discordance_rate=pi).n
        print(f"{d:>10} {pi:>5} | {n:>6} {exact_power(n, pi, d):>11.4f}")


if __name__ == "__main__":
    main()
