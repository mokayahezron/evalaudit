"""Coverage of every evalaudit interval, at more replications than CI runs.

The coverage tests in ``tests/`` run a few hundred to a thousand simulated
datasets each, which is what CI can afford. This script reruns the same
designs with many more, on fresh seeds, so each test's acceptance band can
be checked against a sharper estimate of what a correct implementation
covers. Where coverage can be computed exactly, by listing every possible
dataset and weighting it by its probability, the script does that instead
and the figure has no Monte Carlo error at all.

Every experiment has its own fixed seed, chosen before the first run. The
seeds differ from the ones the tests use, so these runs are independent
replications of the test designs and not extensions of them. Rerun the
script and you get the same table.

How to read a row. ``R`` is the number of simulated datasets, or "exact".
``B`` is bootstrap resamples per interval. ``coverage`` is the share of
intervals that contained the true value. ``s.e.`` is its Monte Carlo
standard error. For rows that pool several intervals per dataset, such as
the five Bradley-Terry ratings, the standard error is clustered on the
dataset, since intervals from one dataset are not independent. ``95% CI``
is the Clopper-Pearson interval on the coverage for independent rows and
coverage plus or minus 1.96 clustered errors otherwise.

The true values. Wilson, Clopper-Pearson, t and Welch rows use the
generating parameter. The paired and independent differences use the
generating difference. Alpha and Fleiss' kappa use the statistic on a large
fixed pool the samples are drawn from, computed by formulas written in this
file. Cohen's kappa uses the closed form for the joint distribution. The
Bradley-Terry ratings use the generating ratings, centred. The clustered
gaps use the gaps the fit converges to on endless data, found by
quadrature and a direct likelihood fit with scipy written in this file.

Exact rows. For Wilson and Clopper-Pearson every count from 0 to n is
scored with the package and weighted by its binomial probability. The same
coverage is also computed from each method's definition as an inverted test
(the score test for Wilson, the two exact binomial tails for
Clopper-Pearson), without the package, and the two must agree. For the
score interval on two independent proportions every pair of counts is
scored and weighted by the product of two binomials, and the independent
check inverts the score statistic at the true difference with the
constrained rates fitted by scipy. For the signed-rank interval the exact
level is one minus twice the null probability at the trimmed rank sum,
taken from a generating function built here. Score_ci's t interval is exact
on normal data by theory, so its row is a check of that.

Which row is which. The two independent bootstrap rows are normal 30/90
(seed 2408) then exponential 40/120 (seed 2409). The two Welch rows are
normal 30 with SD 1 against 90 with SD 2 (2410), then 8 with SD 1 against
12 with SD 3 (2411). The five score rows are 40/40 at 0.6/0.4, 40/40 at
0.9/0.8, 30/90 at 0.85/0.75, 25/60 at 0.5/0.5 and 100/100 at 0.95/0.9.
The Clopper-Pearson rows give the lowest exact coverage over 97 rates
from 0.02 to 0.98, with the mean in the note. The length rows put the
slope times the SD of the length difference at 0.99 (n = 200) and 0.50
(n = 60).

What it shows. The exact rows match their definitions on every dataset.
Wilson swings between 0.935 and 0.970 with the rate, as Wilson does.
Clopper-Pearson never drops under 95%. The score interval for two
proportions sits within 0.2 points of 95% at all five settings. The t
interval and Welch land on 95% within Monte Carlo error. The percentile
bootstraps run a little under, 0.943 for one mean at n = 80, 0.940 for a
paired mean, 0.940 and 0.928 for two independent groups, 0.941 for Cohen's
kappa and 0.948 for Fleiss'. The paired bootstrap was run twice because
the first run, 0.9337, sat 2.4 standard errors under the single-score
bootstrap, which is the same procedure on the same kind of data. The
second run, 0.9440, did not, and the two pool to 0.9406. The profile
likelihood interval in length_bias covers 0.954 at n = 200 and 0.943 at
n = 60. The Wald interval it replaced covered 0.9585 and 0.9553 on the same
seeds. The Bradley-Terry ratings cover 0.944 and the clustered gaps 0.9325.

Recorded output, the run used for the 0.7.0 release:

    Python 3.13.14, numpy 2.5.2, scipy 1.18.1, pandas 3.0.5, evalaudit 0.6.0
    nominal 95% throughout

    experiment                              R     B  seed | coverage  s.e.  95% CI        | runtime
    --------------------------------------------------------------------------------------------------------
    wilson p=0.5 n=50                   exact     -     - | 0.9351 0.0000 0.9351-0.9351 |    0.0s
    wilson p=0.9 n=50                   exact     -     - | 0.9703 0.0000 0.9703-0.9703 |    0.0s
    wilson p=0.3 n=200                  exact     -     - | 0.9466 0.0000 0.9466-0.9466 |    0.1s
    score_ci t n=10                     20000     -  2402 | 0.9505 0.0015 0.9474-0.9535 |    7.2s exact 0.95 by theory
    score_ci t n=80                     20000     -  2403 | 0.9493 0.0016 0.9462-0.9523 |    8.1s exact 0.95 by theory
    score_ci bootstrap n=80              4000  1000  2401 | 0.9433 0.0037 0.9356-0.9502 |    7.1s
    compare_paired bootstrap n=80        4000  1000  2404 | 0.9337 0.0039 0.9256-0.9413 |    7.7s
    compare_paired bootstrap n=80        8000  1000  2420 | 0.9440 0.0026 0.9387-0.9489 |   14.4s
    compare_paired tango 0.75/0.6       10000     -  2405 | 0.9504 0.0022 0.9460-0.9546 |    8.4s
    compare_paired tango 0.95/0.9       10000     -  2406 | 0.9522 0.0021 0.9478-0.9563 |   10.5s
    signed-rank exact level n=20        exact     -     - | 0.9516 0.0000 0.9516-0.9516 |    0.0s
    compare_paired wilcoxon n=20        10000     -  2407 | 0.9522 0.0021 0.9478-0.9563 |   33.0s exact level 0.9516
    compare_independent bootstrap        5000  1000  2408 | 0.9400 0.0034 0.9331-0.9464 |   13.0s
    compare_independent bootstrap        5000  1000  2409 | 0.9284 0.0036 0.9209-0.9354 |   21.9s
    compare_independent welch           20000     -  2410 | 0.9500 0.0015 0.9469-0.9530 |   18.0s
    compare_independent welch           20000     -  2411 | 0.9494 0.0015 0.9463-0.9524 |   15.3s
    compare_independent score           exact     -     - | 0.9483 0.0000 0.9483-0.9483 |    4.2s definition 0.9483, mismatch weight 0.0e+00
    compare_independent score           exact     -     - | 0.9483 0.0000 0.9483-0.9483 |    1.1s definition 0.9483, mismatch weight 0.0e+00
    compare_independent score           exact     -     - | 0.9506 0.0000 0.9506-0.9506 |    5.3s definition 0.9506, mismatch weight 0.0e+00
    compare_independent score           exact     -     - | 0.9493 0.0000 0.9493-0.9493 |    3.1s definition 0.9493, mismatch weight 0.0e+00
    compare_independent score           exact     -     - | 0.9501 0.0000 0.9501-0.9501 |   20.0s definition 0.9501, mismatch weight 0.0e+00
    position_bias clopper-pearson n=60  exact     -     - | 0.9548 0.0000 0.9548-0.9548 |    1.1s minimum shown, mean 0.9670
    position_bias clopper-pearson n=180  exact     -     - | 0.9537 0.0000 0.9537-0.9537 |    8.1s minimum shown, mean 0.9610
    position_bias clopper-pearson n=400  exact     -     - | 0.9512 0.0000 0.9512-0.9512 |   24.1s minimum shown, mean 0.9574
    length_bias profile n=200            4000     -  2418 | 0.9537 0.0033 0.9468-0.9601 |   75.5s 0 without a slope
    length_bias profile n=60             4000     -  2419 | 0.9430 0.0037 0.9354-0.9500 |   48.3s 0 without a slope
    cohens_kappa                         3000   500  2414 | 0.9410 0.0043 0.9320-0.9492 |    6.1s target 0.6214
    fleiss_kappa                         3000   400  2415 | 0.9477 0.0041 0.9391-0.9554 |   22.8s target 0.4072
    judge_validation alpha nominal       2000   400  2413 | 0.9545 0.0047 0.9444-0.9632 |   21.5s
    rater_agreement alpha nominal        2000   400  2412 | 0.9490 0.0049 0.9384-0.9582 |   48.2s
    bradley_terry ratings                1200   200  2416 | 0.9440 0.0032 0.9377-0.9503 |  101.3s clustered on trial, 5 per trial
    bradley_terry gaps, clustered        1500   200  2417 | 0.9325 0.0027 0.9272-0.9379 |  100.8s clustered on trial, 10 per trial

    total runtime 545 s

The runtime was measured with two other studies and the test suite running
on the same machine. The run printed evalaudit 0.6.0 because the editable
install's metadata had not been bumped. The tree was the 0.7.0 working
tree.

The two length_bias rows come from a later run of that step alone, made
when the interval changed from Wald to profile likelihood. It used the
same seeds, printed evalaudit 0.7.0, and took 124 s with another study
running. The total above is the first run's. Run the step alone with
``main((length_profile,))``.

Two coverage tests centre their bands on reference runs of their own
design, 40,000 datasets each. ``bootstrap_test_references`` holds them and
is not part of the main run. Recorded output, the run that confirmed the
counts the test docstrings cite:

    Python 3.13.14, numpy 2.5.2, scipy 1.18.1, pandas 3.0.5, evalaudit 0.7.0
    nominal 95% throughout

    experiment                              R     B  seed | coverage  s.e.  95% CI        | runtime
    --------------------------------------------------------------------------------------------------------
    score_ci bootstrap n=80, test ref   40000  1000  2501 | 0.9435 0.0012 0.9412-0.9457 |   43.3s 37,739 of 40,000 covered
    compare_paired bootstrap, test ref  40000  1000  2502 | 0.9431 0.0012 0.9408-0.9453 |   64.5s 37,723 of 40,000 covered

    total runtime 108 s

The runtime was measured with another engineer's work running on the same
machine.

Run it with::

    python examples/coverage_validation_study.py

and the two reference runs with::

    python examples/coverage_validation_study.py references
"""

from __future__ import annotations

import math
import sys
import time

import numpy as np
import pandas as pd
import scipy
from scipy import optimize, special, stats

import evalaudit
from evalaudit import (
    bradley_terry,
    cohens_kappa,
    compare_independent,
    compare_paired,
    fleiss_kappa,
    judge_validation,
    length_bias,
    position_bias,
    rater_agreement,
    score_ci,
)

CONFIDENCE = 0.95
Z = stats.norm.ppf(0.975)

# One seed per experiment, fixed before the first run. None of them is a
# seed the tests use.
SEEDS = {
    "score_bootstrap": 2401,
    "score_t_small": 2402,
    "score_t_large": 2403,
    "paired_bootstrap": 2404,
    "mcnemar_moderate": 2405,
    "mcnemar_high": 2406,
    "wilcoxon": 2407,
    "independent_bootstrap_normal": 2408,
    "independent_bootstrap_skewed": 2409,
    "welch_moderate": 2410,
    "welch_small": 2411,
    "rater_alpha": 2412,
    "judge_alpha": 2413,
    "cohen_kappa": 2414,
    "fleiss_kappa": 2415,
    "bt_ratings": 2416,
    "bt_gaps_clustered": 2417,
    "length_profile_200": 2418,
    "length_profile_60": 2419,
    "paired_bootstrap_again": 2420,
    # The reference runs behind the bands of two coverage tests. See
    # bootstrap_test_references.
    "score_bootstrap_reference": 2501,
    "paired_bootstrap_reference": 2502,
}

ROWS: list[dict] = []


# --------------------------------------------------------------------------
# Bookkeeping
# --------------------------------------------------------------------------

def record(name, design, R, B, seed, covered=None, total=None,
           per_trial=None, exact=None, started=None, note=""):
    """Add one row. Pass covered and total for independent intervals,
    per_trial for clustered ones, or exact for an enumerated coverage."""
    row = dict(name=name, design=design, R=R, B=B, seed=seed, note=note)
    if exact is not None:
        row.update(coverage=exact, se=0.0, lo=exact, hi=exact)
    elif per_trial is not None:
        x = np.asarray(per_trial, dtype=float)
        cov = float(x.mean())
        se = float(x.std(ddof=1) / math.sqrt(x.size))
        row.update(coverage=cov, se=se, lo=cov - 1.96 * se, hi=cov + 1.96 * se)
    else:
        cov = covered / total
        se = math.sqrt(cov * (1 - cov) / total)
        ci = stats.binomtest(int(covered), int(total)).proportion_ci(
            confidence_level=0.95, method="exact"
        )
        row.update(coverage=cov, se=se, lo=ci.low, hi=ci.high)
    row["seconds"] = 0.0 if started is None else time.perf_counter() - started
    ROWS.append(row)
    print(
        f"{name:<34} {str(R):>6} {str(B):>5} {str(seed):>5} | "
        f"{row['coverage']:.4f} {row['se']:.4f} "
        f"{row['lo']:.4f}-{row['hi']:.4f} | {row['seconds']:6.1f}s {note}",
        flush=True,
    )


def covers(r, target) -> bool:
    return bool(r.ci_low <= target <= r.ci_high)


# --------------------------------------------------------------------------
# Single scores
# --------------------------------------------------------------------------

def wilson_by_definition(k: np.ndarray, n: int, p: float) -> np.ndarray:
    """The Wilson interval is the score test inverted. p is inside it
    exactly when the score statistic at p is no larger than z."""
    return np.abs(k - n * p) <= Z * np.sqrt(n * p * (1 - p))


def wilson_exact():
    for p, n in [(0.5, 50), (0.9, 50), (0.3, 200)]:
        t0 = time.perf_counter()
        k = np.arange(n + 1)
        pmf = stats.binom.pmf(k, n, p)
        package = np.array([
            covers(score_ci([1] * j + [0] * (n - j), method="wilson"), p)
            for j in k
        ])
        definition = wilson_by_definition(k, n, p)
        assert np.array_equal(package, definition), (p, n)
        record(f"wilson p={p} n={n}", "binomial", "exact", "-", "-",
               exact=float(pmf @ package), started=t0)


def score_bootstrap():
    seed, R = SEEDS["score_bootstrap"], 4000
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    c = 0
    for _ in range(R):
        x = rng.normal(3.0, 1.0, 80)
        c += covers(score_ci(x, method="bootstrap", n_boot=1000,
                             seed=int(rng.integers(1_000_000))), 3.0)
    record("score_ci bootstrap n=80", "normal(3,1)", R, 1000, seed, c, R,
           started=t0)


def score_t():
    for key, n in [("score_t_small", 10), ("score_t_large", 80)]:
        seed, R = SEEDS[key], 20000
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        c = 0
        for _ in range(R):
            c += covers(score_ci(rng.normal(0.6, 0.15, n), method="t"), 0.6)
        record(f"score_ci t n={n}", "normal(0.6,0.15)", R, "-", seed, c, R,
               started=t0, note="exact 0.95 by theory")


# --------------------------------------------------------------------------
# Paired differences
# --------------------------------------------------------------------------

def paired_bootstrap():
    # The first run, 4,000 on seed 2404, came out 2.4 standard errors below
    # the single-score bootstrap, which is the same procedure on the same
    # kind of data. The second run on seed 2420 was added to check that.
    # Both rows are kept.
    for key, R in [("paired_bootstrap", 4000), ("paired_bootstrap_again", 8000)]:
        seed = SEEDS[key]
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        c = 0
        for _ in range(R):
            base = rng.normal(0, 1, 80)
            a = base + rng.normal(0, 0.3, 80)
            b = base + rng.normal(-0.5, 0.3, 80)
            c += covers(compare_paired(a, b, method="bootstrap", n_boot=1000,
                                       seed=int(rng.integers(1_000_000))), 0.5)
        record("compare_paired bootstrap n=80", "shared normal + noise", R,
               1000, seed, c, R, started=t0)


def bootstrap_test_references():
    """The reference rates behind the bands of two coverage tests.

    tests/test_scores.py::test_bootstrap_coverage and
    tests/test_compare.py::test_paired_bootstrap_coverage centre their
    bands on these two runs. Each draws 40,000 datasets exactly the way its
    test draws them, on its own seed. The score run takes 80 normal scores
    with mean 3 and SD 1. The paired run takes a shared normal base of 80
    items, adds noise with SD 0.3 to each system, and puts the true
    difference at 0.5. Both use 1,000 resamples, with the inner seed drawn
    from the outer generator after the data, as the tests do. They are not
    part of main(), so the recorded table above stays the run it was. Run
    them with ``python examples/coverage_validation_study.py references``.
    """
    seed, R = SEEDS["score_bootstrap_reference"], 40000
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    c = 0
    for _ in range(R):
        sample = rng.normal(3.0, 1.0, 80)
        r = score_ci(sample, method="bootstrap", n_boot=1000,
                     seed=int(rng.integers(1e6)))
        c += covers(r, 3.0)
    record("score_ci bootstrap n=80, test ref", "normal(3,1)", R, 1000, seed,
           c, R, started=t0, note=f"{c:,} of {R:,} covered")

    seed, R = SEEDS["paired_bootstrap_reference"], 40000
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    c = 0
    for _ in range(R):
        base = rng.normal(0, 1, 80)
        a = base + rng.normal(0, 0.3, 80)
        b = base + rng.normal(-0.5, 0.3, 80)
        r = compare_paired(a, b, method="bootstrap", n_boot=1000,
                           seed=int(rng.integers(1_000_000)))
        c += covers(r, 0.5)
    record("compare_paired bootstrap, test ref", "shared normal + noise", R,
           1000, seed, c, R, started=t0, note=f"{c:,} of {R:,} covered")


def mcnemar():
    for key, (n, p_a, p_b, rho) in [
        ("mcnemar_moderate", (100, 0.75, 0.60, 0.6)),
        ("mcnemar_high", (100, 0.95, 0.90, 0.8)),
    ]:
        seed, R = SEEDS[key], 10000
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        c = 0
        for _ in range(R):
            shared = rng.random(n)
            u_a = np.where(rng.random(n) < rho, shared, rng.random(n))
            u_b = np.where(rng.random(n) < rho, shared, rng.random(n))
            a = (u_a < p_a).astype(int)
            b = (u_b < p_b).astype(int)
            c += covers(compare_paired(a, b, method="mcnemar"), p_a - p_b)
        record(f"compare_paired tango {p_a}/{p_b}", f"n={n} rho={rho}", R,
               "-", seed, c, R, started=t0)


def signed_rank_null_cdf(n: int) -> np.ndarray:
    """Null distribution of the signed-rank sum, as a product of the
    generating polynomials (1 + x^r) for r = 1..n."""
    poly = np.array([1.0])
    for r in range(1, n + 1):
        term = np.zeros(r + 1)
        term[0] = term[r] = 1.0
        poly = np.convolve(poly, term)
    return np.cumsum(poly) / poly.sum()


def wilcoxon():
    n = 20
    cdf = signed_rank_null_cdf(n)
    trim = int(np.nonzero(cdf <= 0.025)[0][-1])
    level = 1 - 2 * cdf[trim]
    record("signed-rank exact level n=20", "any continuous symmetric",
           "exact", "-", "-", exact=float(level))

    seed, R = SEEDS["wilcoxon"], 10000
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    c = 0
    for _ in range(R):
        d = rng.normal(0.5, 1.0, n)
        c += covers(compare_paired(d, np.zeros(n), method="wilcoxon"), 0.5)
    record("compare_paired wilcoxon n=20", "normal(0.5,1)", R, "-", seed,
           c, R, started=t0, note=f"exact level {level:.4f}")


# --------------------------------------------------------------------------
# Independent differences
# --------------------------------------------------------------------------

def independent_bootstrap():
    for key, label, draw in [
        ("independent_bootstrap_normal", "normal 30/90",
         lambda rng: (rng.normal(0.5, 1.0, 30), rng.normal(0.0, 2.0, 90))),
        ("independent_bootstrap_skewed", "exponential 40/120",
         lambda rng: (rng.exponential(1.5, 40), rng.exponential(1.0, 120))),
    ]:
        seed, R = SEEDS[key], 5000
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        c = 0
        for _ in range(R):
            a, b = draw(rng)
            c += covers(compare_independent(
                a, b, method="bootstrap", n_boot=1000,
                seed=int(rng.integers(1_000_000)),
            ), 0.5)
        record(f"compare_independent bootstrap", label, R, 1000, seed, c, R,
               started=t0)


def welch():
    for key, (n_a, s_a, n_b, s_b) in [
        ("welch_moderate", (30, 1.0, 90, 2.0)),
        ("welch_small", (8, 1.0, 12, 3.0)),
    ]:
        seed, R = SEEDS[key], 20000
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        c = 0
        for _ in range(R):
            a = rng.normal(0.5, s_a, n_a)
            b = rng.normal(0.0, s_b, n_b)
            c += covers(compare_independent(a, b, method="t"), 0.5)
        record(f"compare_independent welch",
               f"normal {n_a}(sd {s_a})/{n_b}(sd {s_b})", R, "-", seed, c, R,
               started=t0)


def constrained_rates_by_fit(x1, n1, x2, n2, delta):
    """Maximum likelihood rates under p1 - p2 = delta, by a bounded scalar
    search over p2. Written here so the check does not reuse the cubic."""
    lo = max(0.0, -delta) + 1e-12
    hi = min(1.0, 1.0 - delta) - 1e-12

    def nll(p2):
        p1 = p2 + delta
        return -(special.xlogy(x1, p1) + special.xlog1py(n1 - x1, -p1)
                 + special.xlogy(x2, p2) + special.xlog1py(n2 - x2, -p2))

    p2 = optimize.minimize_scalar(nll, bounds=(lo, hi), method="bounded",
                                  options={"xatol": 1e-13}).x
    return p2 + delta, p2


def mee_exact():
    designs = [
        (40, 40, 0.6, 0.4), (40, 40, 0.9, 0.8), (30, 90, 0.85, 0.75),
        (25, 60, 0.5, 0.5), (100, 100, 0.95, 0.9),
    ]
    cache: dict = {}
    for n1, n2, p1, p2 in designs:
        t0 = time.perf_counter()
        delta = p1 - p2
        if (n1, n2) not in cache:
            lows = np.empty((n1 + 1, n2 + 1))
            highs = np.empty((n1 + 1, n2 + 1))
            for k1 in range(n1 + 1):
                for k2 in range(n2 + 1):
                    r = compare_independent(
                        [1] * k1 + [0] * (n1 - k1), [1] * k2 + [0] * (n2 - k2),
                        method="score",
                    )
                    lows[k1, k2], highs[k1, k2] = r.ci_low, r.ci_high
            cache[(n1, n2)] = (lows, highs)
        lows, highs = cache[(n1, n2)]
        weight = np.outer(stats.binom.pmf(np.arange(n1 + 1), n1, p1),
                          stats.binom.pmf(np.arange(n2 + 1), n2, p2))
        package = (lows <= delta) & (delta <= highs)

        definition = np.zeros_like(package)
        for k1 in range(n1 + 1):
            for k2 in range(n2 + 1):
                d_hat = k1 / n1 - k2 / n2
                if abs(d_hat - delta) < 1e-15:
                    definition[k1, k2] = True
                    continue
                q1, q2 = constrained_rates_by_fit(k1, n1, k2, n2, delta)
                var = q1 * (1 - q1) / n1 + q2 * (1 - q2) / n2
                definition[k1, k2] = abs(d_hat - delta) <= Z * math.sqrt(var)
        mismatch = float(weight[package != definition].sum())
        record(f"compare_independent score", f"{n1}/{n2} p={p1}/{p2}",
               "exact", "-", "-", exact=float((weight * package).sum()),
               started=t0,
               note=f"definition {float((weight * definition).sum()):.4f}, "
                    f"mismatch weight {mismatch:.1e}")


# --------------------------------------------------------------------------
# Agreement and judge
# --------------------------------------------------------------------------

def nominal_alpha(matrix: np.ndarray) -> float:
    """Krippendorff's nominal alpha for a complete (raters x items) matrix,
    from the coincidence matrix."""
    m, _ = matrix.shape
    values = np.unique(matrix)
    counts = np.stack([(matrix == v).sum(axis=0) for v in values], axis=1)
    coincide = counts.T @ counts - np.diag(counts.sum(axis=0))
    coincide = coincide / (m - 1)
    n_c = coincide.sum(axis=1)
    total = n_c.sum()
    disagree = coincide.sum() - np.trace(coincide)
    expected = (n_c.sum() ** 2 - (n_c ** 2).sum()) / (total - 1)
    return float(1 - disagree / expected)


def long_frame(matrix: np.ndarray) -> pd.DataFrame:
    m, n = matrix.shape
    return pd.DataFrame({
        "item_id": np.tile([f"u{j}" for j in range(n)], m),
        "rater_id": np.repeat([f"r{i}" for i in range(m)], n),
        "rating": matrix.ravel().astype(float),
    })


def rater_alpha():
    seed, R = SEEDS["rater_alpha"], 2000
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    size = 6000
    truth = rng.choice([1, 2, 3, 4, 5], size=size)
    pool = np.empty((3, size))
    for i in range(3):
        noise = rng.random(size) < 0.3
        pool[i] = np.where(noise, rng.choice([1, 2, 3, 4, 5], size=size), truth)
    target = nominal_alpha(pool)
    c = 0
    for _ in range(R):
        take = rng.choice(size, size=120, replace=False)
        r = rater_agreement(long_frame(pool[:, take]), n_boot=400,
                            seed=int(rng.integers(1_000_000)))
        c += covers(r, target)
    record("rater_agreement alpha nominal", "3 raters, 120 of 6000", R, 400,
           seed, c, R, started=t0)


def judge_alpha():
    seed, R = SEEDS["judge_alpha"], 2000
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    size = 6000
    human = rng.choice([1, 2, 3, 4, 5], size=size)
    noisy = rng.random(size) < 0.3
    judge = np.where(noisy, rng.choice([1, 2, 3, 4, 5], size=size), human)
    target = nominal_alpha(np.vstack([human, judge]).astype(float))
    c = 0
    for _ in range(R):
        take = rng.choice(size, size=150, replace=False)
        r = judge_validation(human[take], judge[take], n_boot=400,
                             seed=int(rng.integers(1_000_000)))
        c += covers(r, target)
    record("judge_validation alpha nominal", "150 of 6000", R, 400, seed,
           c, R, started=t0)


COHEN_JOINT = np.array([
    [0.30, 0.05, 0.02],
    [0.06, 0.25, 0.04],
    [0.03, 0.05, 0.20],
])


def cohen():
    seed, R = SEEDS["cohen_kappa"], 3000
    t0 = time.perf_counter()
    observed = np.trace(COHEN_JOINT)
    expected = COHEN_JOINT.sum(axis=1) @ COHEN_JOINT.sum(axis=0)
    target = (observed - expected) / (1 - expected)
    rng = np.random.default_rng(seed)
    c = 0
    for _ in range(R):
        cells = rng.choice(9, size=120, p=COHEN_JOINT.ravel())
        k = cohens_kappa(cells // 3, cells % 3, n_boot=500,
                         seed=int(rng.integers(2 ** 32)))
        c += covers(k, target)
    record("cohens_kappa", "3x3 joint, n=120", R, 500, seed, c, R,
           started=t0, note=f"target {target:.4f}")


def fleiss_on(table: np.ndarray) -> float:
    """Fleiss' kappa from an (items x categories) count table."""
    m = table.sum(axis=1)[0]
    per_item = ((table ** 2).sum(axis=1) - m) / (m * (m - 1))
    shares = table.sum(axis=0) / table.sum()
    chance = (shares ** 2).sum()
    return float((per_item.mean() - chance) / (1 - chance))


def fleiss():
    seed, R = SEEDS["fleiss_kappa"], 3000
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    size = 20000
    truth = rng.choice(3, size=size, p=[0.5, 0.3, 0.2])
    noisy = rng.random((size, 3)) < 0.35
    pool = np.where(noisy, rng.choice(3, size=(size, 3)), truth[:, None])
    target = fleiss_on(np.stack([(pool == c).sum(axis=1) for c in range(3)],
                                axis=1))
    c = 0
    for _ in range(R):
        take = pool[rng.choice(size, size=100, replace=False)]
        k = fleiss_kappa(long_frame(take.T), n_boot=400,
                         seed=int(rng.integers(2 ** 32)))
        c += covers(k, target)
    record("fleiss_kappa", "3 per item, 100 of 20000", R, 400, seed, c, R,
           started=t0, note=f"target {target:.4f}")


# --------------------------------------------------------------------------
# Judge position and length
# --------------------------------------------------------------------------

def clopper_pearson_by_definition(k, n, p):
    """p is inside the Clopper-Pearson interval for k of n exactly when
    neither one-sided exact binomial test rejects at 2.5%."""
    upper_tail = stats.binom.sf(k - 1, n, p)   # P(X >= k)
    lower_tail = stats.binom.cdf(k, n, p)      # P(X <= k)
    return (upper_tail > 0.025) & (lower_tail > 0.025)


def position_exact():
    for n in (60, 180, 400):
        t0 = time.perf_counter()
        k = np.arange(n + 1)
        lows, highs = np.empty(n + 1), np.empty(n + 1)
        for j in k:
            frame = pd.DataFrame({
                "pair_id": [f"p{i}" for i in range(n)],
                "option_a": [f"p{i}x" for i in range(n)],
                "option_b": [f"p{i}y" for i in range(n)],
            })
            frame["winner"] = np.where(np.arange(n) < j, frame["option_a"],
                                       frame["option_b"])
            r = position_bias(frame)
            lows[j], highs[j] = r.ci_low, r.ci_high
        grid = np.linspace(0.02, 0.98, 97)
        exact = []
        for p in grid:
            pmf = stats.binom.pmf(k, n, p)
            package = (lows <= p) & (p <= highs)
            assert np.array_equal(package, clopper_pearson_by_definition(k, n, p))
            exact.append(float(pmf @ package))
        exact = np.array(exact)
        record(f"position_bias clopper-pearson n={n}", "97 rates 0.02-0.98",
               "exact", "-", "-", exact=float(exact.min()), started=t0,
               note=f"minimum shown, mean {exact.mean():.4f}")


def length_profile():
    for key, n, slope_sd in [("length_profile_200", 200, 1.0),
                             ("length_profile_60", 60, 0.5)]:
        seed, R = SEEDS[key], 4000
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        slope = slope_sd / 100.0
        c = unfitted = 0
        for _ in range(R):
            len_a = rng.normal(500.0, 70.0, n)
            len_b = rng.normal(500.0, 70.0, n)
            p = special.expit(0.2 + slope * (len_a - len_b))
            chose_a = (rng.random(n) < p).astype(int)
            r = length_bias(chose_a, np.column_stack([len_a, len_b]))
            if not np.isfinite(r.ci_low):
                unfitted += 1
                continue
            c += r.ci_low <= slope <= r.ci_high
        record(f"length_bias profile n={n}", f"slope x sd(diff) = {slope_sd * 0.99:.2f}",
               R, "-", seed, c, R, started=t0, note=f"{unfitted} without a slope")


# --------------------------------------------------------------------------
# Bradley-Terry
# --------------------------------------------------------------------------

def round_robin(rng, truth: dict, n_per_pair: int) -> pd.DataFrame:
    names = list(truth)
    a_list, b_list = [], []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            a_list += [a] * n_per_pair
            b_list += [b] * n_per_pair
    a_arr, b_arr = np.array(a_list), np.array(b_list)
    gap = np.array([truth[x] for x in a_arr]) - np.array([truth[y] for y in b_arr])
    a_won = rng.random(gap.size) < special.expit(gap)
    return pd.DataFrame({
        "item_id": [f"q{k}" for k in range(gap.size)],
        "model_a": a_arr, "model_b": b_arr,
        "winner": np.where(a_won, a_arr, b_arr),
    })


def bt_ratings():
    seed, R = SEEDS["bt_ratings"], 1200
    t0 = time.perf_counter()
    truth = {"a": 1.0, "b": 0.5, "c": 0.0, "d": -0.5, "e": -1.0}
    centre = np.mean(list(truth.values()))
    rng = np.random.default_rng(seed)
    per_trial = []
    for k in range(R):
        r = bradley_terry(round_robin(rng, truth, 120), n_boot=200, seed=k,
                          reference="c")
        table = r.ratings.set_index("model")
        shift = table["rating"].mean()
        hits = [
            table.loc[m, "ci_low"] <= truth[m] - centre + shift
            <= table.loc[m, "ci_high"] for m in truth
        ]
        per_trial.append(np.mean(hits))
    record("bradley_terry ratings", "5 models, 120 per pair", R, 200, seed,
           per_trial=per_trial, started=t0, note="clustered on trial, 5 per trial")


def bt_limit_gaps(theta: np.ndarray, tau: float) -> np.ndarray:
    """Gaps the fit converges to on endless clustered data, by quadrature
    and a direct likelihood fit with scipy."""
    nodes, weights = np.polynomial.hermite_e.hermegauss(80)
    m = len(theta)
    credit = np.zeros((m, m))
    for i in range(m):
        for j in range(m):
            if i != j:
                shift = theta[i] - theta[j] + math.sqrt(2.0) * tau * nodes
                credit[i, j] = np.sum(weights * special.expit(shift)) / math.sqrt(2 * math.pi)

    def nll(free):
        r = np.concatenate([[0.0], free])
        diff = r[:, None] - r[None, :]
        return -np.sum(credit * special.log_expit(diff))

    fit = optimize.minimize(nll, np.zeros(m - 1), method="BFGS",
                            options={"gtol": 1e-12})
    r = np.concatenate([[0.0], fit.x])
    return r[:, None] - r[None, :]


def clustered(rng, theta, n_items, per_item, tau) -> pd.DataFrame:
    m = len(theta)
    names = np.array([f"m{k}" for k in range(m)])
    pairs = np.array([(i, j) for i in range(m) for j in range(i + 1, m)])
    items = np.repeat(np.arange(n_items), per_item)
    pick = rng.integers(0, len(pairs), n_items * per_item)
    a, b = pairs[pick, 0], pairs[pick, 1]
    shift = rng.normal(0.0, tau, size=(n_items, m))
    strength = theta[a] + shift[items, a] - theta[b] - shift[items, b]
    a_won = rng.random(len(a)) < special.expit(strength)
    return pd.DataFrame({
        "item_id": [f"p{k}" for k in items], "model_a": names[a],
        "model_b": names[b], "winner": np.where(a_won, names[a], names[b]),
    })


def bt_gaps_clustered():
    seed, R = SEEDS["bt_gaps_clustered"], 1500
    t0 = time.perf_counter()
    theta = np.array([0.8, 0.4, 0.0, -0.4, -0.8])
    gaps = bt_limit_gaps(theta, 0.7)
    index = {f"m{k}": k for k in range(5)}
    rng = np.random.default_rng(seed)
    per_trial = []
    for k in range(R):
        r = bradley_terry(clustered(rng, theta, 60, 20, 0.7), n_boot=200, seed=k)
        target = np.array([gaps[index[a], index[b]]
                           for a, b in zip(r.pairs["model_a"], r.pairs["model_b"])])
        hit = (r.pairs["ci_low"].to_numpy() <= target) & (target <= r.pairs["ci_high"].to_numpy())
        per_trial.append(hit.mean())
    record("bradley_terry gaps, clustered", "5 models, 60 items x 20, tau 0.7",
           R, 200, seed, per_trial=per_trial, started=t0,
           note="clustered on trial, 10 per trial")


def main(steps=None) -> None:
    print(
        f"Python {sys.version.split()[0]}, numpy {np.__version__}, "
        f"scipy {scipy.__version__}, pandas {pd.__version__}, "
        f"evalaudit {evalaudit.__version__}"
    )
    print(f"nominal {CONFIDENCE:.0%} throughout")
    print()
    print(f"{'experiment':<34} {'R':>6} {'B':>5} {'seed':>5} | coverage  s.e.  "
          f"95% CI        | runtime")
    print("-" * 104)
    started = time.perf_counter()
    if steps is None:
        steps = (wilson_exact, score_t, score_bootstrap, paired_bootstrap,
                 mcnemar, wilcoxon, independent_bootstrap, welch, mee_exact,
                 position_exact, length_profile, cohen, fleiss, judge_alpha,
                 rater_alpha, bt_ratings, bt_gaps_clustered)
    for step in steps:
        step()
    print()
    print(f"total runtime {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    if sys.argv[1:] == ["references"]:
        main((bootstrap_test_references,))
    else:
        main()
