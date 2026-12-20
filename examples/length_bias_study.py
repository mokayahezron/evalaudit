"""How the length_bias interval and p-value behave, and what the fit misses.

length_bias fits a logistic curve of the judge's pick on the signed length
difference. It reports the profile likelihood interval on the slope and the
likelihood ratio p-value. This script measures four things the docstring
and the README quote.

Coverage and false alarms. Each option's length is normal with mean 500 and
SD 70, so the difference has an SD of 99 characters. The judge picks the
first option with probability expit(0.2 + slope * difference). Coverage is
run at a slope of 0.01, which is about 1 on the log-odds scale per SD of
difference. False alarms are run at a slope of 0, a judge that ignores
length. "no interval" is the share of datasets with no finite slope, nearly
all of them because one cut in the length difference splits the picks.
Coverage is over the rest. "false alarms" is the share of all the datasets
at a slope of 0 where length_bias says the data show an association, from
the fit or from the exact probability of a split. Each row is 10,000
datasets for each of the two, so the standard error of a figure near 95% or
5% is 0.22 points.

One contrary pick. Forty pairs have length differences of 10 to 200
characters in steps of 10, each way round. The judge picks the longer
answer on 39 of them. The table gives the p-value for each place the miss
can fall, with the Wald p-value the package used until 0.7.0 beside it. A
miss at the smallest gap still splits the pairs cleanly, and its row gives
the exact chance of that split.

A judge that favours length at every gap. The judge picks the longer answer
on 75% of pairs, whatever the gap. There are 100 pairs, and the size of the
gap is normal or log-normal. "missed" is the share of 4,000 datasets where
length_bias does not report an association. "sign test" is the share where
an exact sign test on the count of longer picks, at 5%, misses it.

Every experiment has its own seed, so a rerun gives the same figures.

Recorded output, Python 3.13.14, numpy 2.5.2, scipy 1.18.1, pandas 3.0.5,
evalaudit 0.7.0. The run took 26 minutes with the test suite and other
studies running on the same machine.

    10,000 datasets per cell, 95% level.

    pairs  coverage  no interval  false alarms
       10    95.14%        8.64%         9.09%
       20    93.32%        0.20%         6.88%
       40    94.15%        0.00%         5.80%
      100    94.87%        0.00%         5.18%
      200    95.17%        0.00%         5.18%

    40 pairs, the longer answer picked on 39.

    gap at the miss  likelihood ratio p  Wald p
                 10             1.5e-11  clean split
                 20             1.1e-12  0.121
                 30             3.0e-12  0.056
                 40             6.5e-12  0.033
                 50             1.3e-11  0.022
                100             1.6e-10  0.005
                150             1.1e-09  0.002
                200             5.2e-09  0.001

    100 pairs, the longer answer picked on 75% at any gap, 4,000 datasets.

    size of the gap         missed  sign test
    normal, SD 99             1.4%       0.1%
    log-normal, log SD 1      8.8%       0.1%
    log-normal, log SD 2     44.4%       0.1%

What it shows. The profile likelihood interval covers within 1.7 points of
95% at every size, lowest at 20 pairs, and within the Monte Carlo error
from 100 pairs. The likelihood ratio test it inverts runs liberal on few
pairs. It flags a judge that ignores length on 9.1% of datasets at 10
pairs and 6.9% at 20, and is near 5% from 100 pairs. One contrary pick no
longer hides a judge that took the longer answer on 39 of 40 pairs. The
Wald test missed it at gaps of 20 and 30, and the likelihood ratio test
gives p below 1e-8 wherever the miss falls. The fit reads the size of the
gap, so a judge that takes the longer answer at the same rate at every
gap can pass it unseen when the gaps are very uneven. The share of longer
picks, which the summary always prints, and a sign test on it, catch that
judge.
"""

import math

import numpy as np
from scipy import optimize, special, stats

from evalaudit import length_bias

RUNS = 10_000
GAP_RUNS = 4_000
SIZES = (10, 20, 40, 100, 200)
SLOPE = 0.01
INTERCEPT = 0.2


def dataset(rng, n, slope):
    lengths = rng.normal(500.0, 70.0, (n, 2))
    chance = special.expit(INTERCEPT + slope * (lengths[:, 0] - lengths[:, 1]))
    return (rng.random(n) < chance).astype(int), lengths


def shows_association(r):
    """Whether the summary says the data show an association.

    A split counts when its exact probability is at most 5%, the rule the
    summary uses.
    """
    if r.status == "fitted":
        return not r.ci_low <= 0 <= r.ci_high
    return r.separated and r.separation_p_value <= 0.05


def coverage(n, seed):
    rng = np.random.default_rng(seed)
    fitted = covered = 0
    for _ in range(RUNS):
        picks, lengths = dataset(rng, n, SLOPE)
        r = length_bias(picks, lengths)
        if r.status == "fitted":
            fitted += 1
            covered += r.ci_low <= SLOPE <= r.ci_high
    return fitted, covered


def false_alarms(n, seed):
    rng = np.random.default_rng(seed)
    return sum(
        shows_association(length_bias(*dataset(rng, n, 0.0)))
        for _ in range(RUNS)
    )


def wald_p(x, y):
    """The Wald p-value of the same fit, from scipy's own optimiser."""
    u = x / x.std()
    sign = np.where(y == 1, 1.0, -1.0)

    def loss(beta):
        return np.sum(np.logaddexp(0, -sign * (beta[0] + beta[1] * u)))

    def gradient(beta):
        miss = sign * special.expit(-sign * (beta[0] + beta[1] * u))
        return -np.array([miss.sum(), miss @ u])

    best = optimize.minimize(
        loss, np.zeros(2), jac=gradient, method="BFGS",
        options={"gtol": 1e-9},
    ).x
    p = special.expit(best[0] + best[1] * u)
    design = np.column_stack([np.ones_like(u), u])
    information = (design.T * (p * (1 - p))) @ design
    se = math.sqrt(np.linalg.inv(information)[1, 1])
    return 2 * stats.norm.sf(abs(best[1]) / se)


def one_contrary_pick():
    gaps = np.arange(10.0, 210.0, 10.0)
    difference = np.concatenate([gaps, -gaps])
    lengths = np.column_stack([500 + difference, np.full(40, 500.0)])
    rows = []
    for at, gap in enumerate(gaps):
        picks = (difference > 0).astype(int)
        picks[at] = 0
        r = length_bias(picks, lengths)
        if r.separated:
            rows.append((gap, r.separation_p_value, None))
        else:
            rows.append((gap, r.p_value, wald_p(difference, picks)))
    return rows


GAP_SHAPES = {
    "normal, SD 99": lambda rng, n: np.abs(rng.normal(0.0, 99.0, n)),
    "log-normal, log SD 1": lambda rng, n: rng.lognormal(4.2, 1.0, n),
    "log-normal, log SD 2": lambda rng, n: rng.lognormal(4.2, 2.0, n),
}


def favours_length_at_every_gap(shape, seed, n=100, rate=0.75):
    rng = np.random.default_rng(seed)
    missed = sign_missed = 0
    for _ in range(GAP_RUNS):
        gap = GAP_SHAPES[shape](rng, n)
        first_is_longer = rng.random(n) < 0.5
        picks_longer = rng.random(n) < rate
        lengths = np.column_stack([
            np.where(first_is_longer, gap, 0.0),
            np.where(first_is_longer, 0.0, gap),
        ]) + 100.0
        r = length_bias((first_is_longer == picks_longer).astype(int), lengths)
        missed += not shows_association(r)
        k = int(picks_longer.sum())
        sign_missed += stats.binomtest(k, n, 0.5).pvalue >= 0.05
    return missed, sign_missed


def main():
    print(f"{RUNS:,} datasets per cell, 95% level.")
    print()
    print("pairs  coverage  no interval  false alarms")
    for i, n in enumerate(SIZES):
        fitted, covered = coverage(n, 5100 + i)
        alarms = false_alarms(n, 5200 + i)
        print(f"{n:>5}  {covered / fitted:>8.2%}  {1 - fitted / RUNS:>11.2%}"
              f"  {alarms / RUNS:>12.2%}")
    print()
    print("40 pairs, the longer answer picked on 39.")
    print()
    print("gap at the miss  likelihood ratio p  Wald p")
    for gap, p, wald in one_contrary_pick():
        if gap in (10, 20, 30, 40, 50, 100, 150, 200):
            old = "clean split" if wald is None else f"{wald:.3f}"
            print(f"{gap:>15.0f}  {p:>18.1e}  {old}")
    print()
    print(f"100 pairs, the longer answer picked on 75% at any gap, "
          f"{GAP_RUNS:,} datasets.")
    print()
    print("size of the gap         missed  sign test")
    for i, shape in enumerate(GAP_SHAPES):
        missed, sign_missed = favours_length_at_every_gap(shape, 5300 + i)
        print(f"{shape:<22}  {missed / GAP_RUNS:>6.1%}  "
              f"{sign_missed / GAP_RUNS:>9.1%}")


if __name__ == "__main__":
    main()
