"""Pointwise and family-wise coverage of the Bradley-Terry gap intervals.

``bradley_terry`` puts a percentile bootstrap interval on the gap between
every pair of models and calls a pair separable when that interval excludes
zero. Each interval is pointwise. It is built to cover its own pair at the
stated confidence, with no adjustment for how many pairs there are. Six
models make fifteen pairs, and a reader who scans all fifteen for the ones
that separate is reading them as a family. This script measures what that
costs.

For each experiment it reports:

    marginal      share of all gap intervals, over every pair and every
                  simulated benchmark, that contain the true gap
    simultaneous  share of simulated benchmarks in which every one of the
                  fifteen intervals contains its true gap at once
    false sep.    share of benchmarks with at least one false separation.
                  Under the null every true gap is zero, so any separable
                  pair is false. Elsewhere no true gap is zero, so a false
                  separation is a pair separated in the wrong direction.
    mean sep.     average number of separable pairs per benchmark

Standard errors. The simultaneous and false separation figures are one
yes or no per benchmark, so their errors are binomial. The marginal figure
pools fifteen correlated intervals per benchmark, so its error is clustered
on the benchmark.

The true gap. Where comparisons are independent the model is the one the
fit assumes, so the true gap is the difference of the generating strengths.
Where prompts shift strengths the fit converges to something else, because
averaging over prompt shifts pulls every win rate toward a half. The true
gap there is the limit of the fit on endless data, found by quadrature and
a direct likelihood fit with scipy. Under the clustered null that limit is
zero for every pair by symmetry.

The designs. Six models throughout. "README" strengths are the ones in the
README's pairwise example, 0.55, 0.35, 0.15, -0.05, -0.30 and -0.70. The
null puts all six at zero. "Balanced" gives every pair the same number of
comparisons, one comparison per item. "Unbalanced" gives the fifteen pairs
fixed counts from 120 down to 6, with the same total of 600. "Clustered"
deals comparisons over prompts, each prompt shifting every model's strength
by a normal draw with spread tau on the log-odds scale, with pairs drawn
uniformly, and the default item resampling. Small designs have 150
comparisons and moderate ones 600 or 3,000.

Every experiment has its own fixed seed, chosen before the first run, and
every experiment that was run is in the table. A benchmark the function
refuses, because a resample left a model unbeaten too often or the data
split, has no interval. Those are counted in the ``refused`` column and
left out of every rate.

The verdict. Averaged over the fifteen pairs, the intervals cover their
own gaps close to 95% of the time, between 93.9% and 94.9% here. All
fifteen cover at once in only 57% to 63% of
benchmarks. With six equally strong models, at least one pair comes out
separable in 38% to 43% of benchmarks, at every size and design tried.
More comparisons do not lower that rate, because each pair keeps its own
5% chance and there are fifteen of them. When the models really differ,
wrong-direction separations are rare, 3.4% of benchmarks at 150
comparisons and at most 1.3% at 600 or more.

Recorded output, the run used for the 0.7.0 release:

    Python 3.13.14, numpy 2.5.2, scipy 1.18.1, pandas 3.0.5, evalaudit 0.6.0
    500 resamples per fit, nominal 95% per pair, 15 pairs, item resampling (the default)

    experiment                             N    R ref  seed |        marginal    simultaneous      false sep. mean sep. |   time
    ----------------------------------------------------------------------------------------------------------------------------
    null, balanced, 600                  600 1000   0  5101 |   0.946 (0.003)   0.614 (0.015)   0.386 (0.015)      0.82 |    54s
    README, balanced, 600                600 1000   0  5102 |   0.942 (0.003)   0.593 (0.016)   0.004 (0.002)     10.01 |    71s
    null, unbalanced, 600                600 1000   0  5103 |   0.945 (0.003)   0.623 (0.015)   0.377 (0.015)      0.82 |    57s
    README, unbalanced, 600              600 1000   0  5104 |   0.943 (0.003)   0.616 (0.015)   0.007 (0.003)      9.47 |    68s
    null, balanced, small 150            150 1000   0  5105 |   0.941 (0.003)   0.589 (0.016)   0.411 (0.016)      0.89 |    42s
    README, balanced, small 150          150 1000   0  5106 |   0.944 (0.003)   0.605 (0.015)   0.034 (0.006)      5.33 |    34s
    null, balanced, 3000                3000  500   0  5107 |   0.948 (0.004)   0.596 (0.022)   0.404 (0.022)      0.78 |   116s
    README, balanced, 3000              3000  500   0  5108 |   0.949 (0.004)   0.630 (0.022)   0.000 (0.000)     13.81 |   150s
    null, clustered 60x10, tau 0.7       600 1000   0  5109 |   0.939 (0.003)   0.566 (0.016)   0.434 (0.016)      0.91 |    84s
    README, clustered 60x10, tau 0.7     600 1000   0  5110 |   0.942 (0.003)   0.578 (0.016)   0.013 (0.004)      8.07 |    77s

    total runtime 752 s

The run printed evalaudit 0.6.0 because the editable install's metadata
had not been bumped. The tree was the 0.7.0 working tree.

Run it with::

    python examples/simultaneous_coverage_study.py
"""

from __future__ import annotations

import math
import sys
import time
from itertools import combinations

import numpy as np
import pandas as pd
import scipy
from scipy import optimize, special, stats

import evalaudit
from evalaudit import bradley_terry

MODELS = [f"m{k + 1}" for k in range(6)]
README = np.array([0.55, 0.35, 0.15, -0.05, -0.30, -0.70])
NULL = np.zeros(6)
PAIRS = list(combinations(range(6), 2))
UNBALANCED = [120, 80, 70, 60, 50, 40, 35, 30, 25, 20, 20, 20, 12, 12, 6]
assert sum(UNBALANCED) == 600 and len(UNBALANCED) == len(PAIRS)
CONFIDENCE = 0.95
N_BOOT = 500

# name, strengths, design, size, tau, trials, seed. Fixed before running.
EXPERIMENTS = [
    ("null, balanced, 600", NULL, "balanced", 40, 0.0, 1000, 5101),
    ("README, balanced, 600", README, "balanced", 40, 0.0, 1000, 5102),
    ("null, unbalanced, 600", NULL, "unbalanced", None, 0.0, 1000, 5103),
    ("README, unbalanced, 600", README, "unbalanced", None, 0.0, 1000, 5104),
    ("null, balanced, small 150", NULL, "balanced", 10, 0.0, 1000, 5105),
    ("README, balanced, small 150", README, "balanced", 10, 0.0, 1000, 5106),
    ("null, balanced, 3000", NULL, "balanced", 200, 0.0, 500, 5107),
    ("README, balanced, 3000", README, "balanced", 200, 0.0, 500, 5108),
    ("null, clustered 60x10, tau 0.7", NULL, "clustered", (60, 10), 0.7, 1000, 5109),
    ("README, clustered 60x10, tau 0.7", README, "clustered", (60, 10), 0.7, 1000, 5110),
]


def round_robin(rng, theta, counts) -> pd.DataFrame:
    """Independent comparisons, ``counts[k]`` of them for pair k, one per
    item."""
    a = np.repeat([i for i, _ in PAIRS], counts)
    b = np.repeat([j for _, j in PAIRS], counts)
    a_won = rng.random(a.size) < special.expit(theta[a] - theta[b])
    names = np.array(MODELS)
    return pd.DataFrame({
        "item_id": [f"q{k}" for k in range(a.size)],
        "model_a": names[a], "model_b": names[b],
        "winner": np.where(a_won, names[a], names[b]),
    })


def clustered(rng, theta, n_items, per_item, tau) -> pd.DataFrame:
    """Comparisons dealt over prompts. Each prompt shifts every model by
    its own normal draw, and the pair for each comparison is uniform."""
    items = np.repeat(np.arange(n_items), per_item)
    pick = rng.integers(0, len(PAIRS), items.size)
    a = np.array([PAIRS[k][0] for k in pick])
    b = np.array([PAIRS[k][1] for k in pick])
    shift = rng.normal(0.0, tau, size=(n_items, 6))
    strength = theta[a] + shift[items, a] - theta[b] - shift[items, b]
    a_won = rng.random(a.size) < special.expit(strength)
    names = np.array(MODELS)
    return pd.DataFrame({
        "item_id": [f"p{k}" for k in items], "model_a": names[a],
        "model_b": names[b], "winner": np.where(a_won, names[a], names[b]),
    })


def limit_gaps(theta, tau) -> np.ndarray:
    """Matrix of true gaps. With tau = 0 these are the strength
    differences. Otherwise they are where the fit settles on endless data."""
    if tau == 0:
        return theta[:, None] - theta[None, :]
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
        return -np.sum(credit * special.log_expit(r[:, None] - r[None, :]))

    fit = optimize.minimize(nll, np.zeros(m - 1), method="BFGS",
                            options={"gtol": 1e-12})
    r = np.concatenate([[0.0], fit.x])
    return r[:, None] - r[None, :]


def run(name, theta, design, size, tau, trials, seed) -> dict:
    started = time.perf_counter()
    gaps = limit_gaps(theta, tau)
    index = {m: k for k, m in enumerate(MODELS)}
    is_null = bool(np.all(theta == theta[0]))
    rng = np.random.default_rng(seed)
    marginal, simultaneous, false_sep, n_sep = [], [], [], []
    refused = 0
    n_comparisons = 0
    for k in range(trials):
        if design == "balanced":
            data = round_robin(rng, theta, [size] * len(PAIRS))
        elif design == "unbalanced":
            data = round_robin(rng, theta, UNBALANCED)
        else:
            data = clustered(rng, theta, size[0], size[1], tau)
        n_comparisons = len(data)
        r = bradley_terry(data, n_boot=N_BOOT, seed=k, confidence=CONFIDENCE)
        if not r.has_interval:
            refused += 1
            continue
        p = r.pairs
        target = np.array([gaps[index[a], index[b]]
                           for a, b in zip(p["model_a"], p["model_b"])])
        low, high = p["ci_low"].to_numpy(), p["ci_high"].to_numpy()
        hit = (low <= target) & (target <= high)
        separable = (low > 0) | (high < 0)
        if is_null:
            wrong = separable
        else:
            wrong = ((low > 0) & (target < 0)) | ((high < 0) & (target > 0))
        marginal.append(hit.mean())
        simultaneous.append(hit.all())
        false_sep.append(wrong.any())
        n_sep.append(separable.sum())

    used = len(marginal)
    m = np.array(marginal, dtype=float)
    out = dict(
        name=name, trials=trials, used=used, refused=refused, seed=seed,
        n_comparisons=n_comparisons, tau=tau,
        marginal=m.mean(), marginal_se=m.std(ddof=1) / math.sqrt(used),
        simultaneous=float(np.mean(simultaneous)),
        false_sep=float(np.mean(false_sep)),
        mean_sep=float(np.mean(n_sep)),
        seconds=time.perf_counter() - started,
    )
    out["simultaneous_se"] = math.sqrt(out["simultaneous"] * (1 - out["simultaneous"]) / used)
    out["false_sep_se"] = math.sqrt(out["false_sep"] * (1 - out["false_sep"]) / used)
    return out


def main() -> None:
    print(
        f"Python {sys.version.split()[0]}, numpy {np.__version__}, "
        f"scipy {scipy.__version__}, pandas {pd.__version__}, "
        f"evalaudit {evalaudit.__version__}"
    )
    print(f"{N_BOOT} resamples per fit, nominal {CONFIDENCE:.0%} per pair, 15 pairs, "
          f"item resampling (the default)")
    print()
    header = (
        f"{'experiment':<34} {'N':>5} {'R':>4} {'ref':>3} {'seed':>5} | "
        f"{'marginal':>15} {'simultaneous':>15} {'false sep.':>15} "
        f"{'mean sep.':>9} | {'time':>6}"
    )
    print(header)
    print("-" * len(header))
    started = time.perf_counter()
    for spec in EXPERIMENTS:
        o = run(*spec)
        print(
            f"{o['name']:<34} {o['n_comparisons']:>5} {o['used']:>4} "
            f"{o['refused']:>3} {o['seed']:>5} | "
            f"{o['marginal']:>7.3f} ({o['marginal_se']:.3f}) "
            f"{o['simultaneous']:>7.3f} ({o['simultaneous_se']:.3f}) "
            f"{o['false_sep']:>7.3f} ({o['false_sep_se']:.3f}) "
            f"{o['mean_sep']:>9.2f} | {o['seconds']:>5.0f}s",
            flush=True,
        )
    print()
    print(f"total runtime {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
