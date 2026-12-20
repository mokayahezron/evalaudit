"""Two measurements quoted in evalaudit/compare.py, rerun.

compare.py quotes two sets of figures that come from this script. It
measures each one on stated designs, so the text can be checked.

Claim 1, the signed-rank interval on binary data. compare_paired refuses
method='wilcoxon' when the differences take one or two distinct values, as
0/1 scores always do. The refusal says the interval contradicted its own
p-value on about 28% of simulated binary samples. The _wilcoxon docstring
says that over 600 samples a bound sat exactly on zero beside a rejecting
p-value on 27% of them, 59% of the samples where the p-value rejected, and
that the two disagreed about zero on 28% of 8,000 samples.

Each sample is a paired binary eval drawn from the eight settings in
examples/interval_method_study.py, with a shared latent item difficulty.
The package refuses these samples, so the script builds the interval and
the p-value itself, from the same parts _wilcoxon uses. It leaves out one
step, the minimum number of items that differ, since 246 of the 8,000
samples fall below it. On every sample that meets the minimum it runs
_wilcoxon too and checks that the two agree.

"contradicts" is the share of samples where the interval and the p-value
disagree about zero at 5%. "zero bound and p<0.05" is the share where a
bound sits exactly on zero while the p-value rejects. "of rejections" is
that count over the samples whose p-value rejects. "of zero bounds" is that
count over the samples with a bound on zero.

Claim 2, Miettinen-Nurminen against Mee. The _score_diff_ci docstring says
that over 22,223 tables at eight pairs of group sizes the N / (N - 1)
correction produced 26 disagreements with the pooled z test where Mee
produces none, that exact coverage of the two matched to four decimals at
four of five settings and differed by 0.002 at the fifth, and that
Miettinen-Nurminen intervals were 0.3 to 0.7 percent wider in expected
width. Here every table at the stated group sizes is scored both ways, and
coverage and expected width are computed exactly, by weighting every table
by its probability, at five settings. Exact computation has no Monte Carlo
error. The Miettinen-Nurminen bounds reuse the package's score statistic
and divide it by sqrt(N / (N - 1)), which is what multiplying the variance
by that factor does.

The result. Every figure quoted in compare.py matches the output below.

Claim 1. The interval and the p-value disagreed about zero on 27.5% of 600
samples, 75 from each of the eight settings, and on 28.5% of 8,000. On the
600, a bound sat exactly on zero while the p-value rejected on 27.2% of all
samples and on 58.6% of the samples whose p-value rejected. On binary data
the interval can only land on -1, 0 or 1, so it cannot follow the test.

Claim 2. Mee never disagrees with the pooled z test on the 22,223 tables.
Miettinen-Nurminen disagrees on 26 of them. Exact coverage of the two
differed by 0.0019 at groups of 30 and 90 with rates 0.85 and 0.75, and
matched to four decimals at the other four settings. Expected width was
0.28% to 0.68% larger for Miettinen-Nurminen.

Recorded output:

    Python 3.13.14, numpy 2.5.2, scipy 1.18.1, evalaudit 0.7.0

    Claim 1. Signed-rank interval against its p-value on binary data.
      75 per setting, 600 samples scored, 0 with every item tied left out
        contradicts            0.275  (165 of 600)
        zero bound and p<0.05  0.272  (163 of 600)
        of rejections          0.586  (163 of 278)
        of zero bounds         0.368  (163 of 443)
      1000 per setting, 8000 samples scored, 0 with every item tied left out
        contradicts            0.285  (2280 of 8000)
        zero bound and p<0.05  0.280  (2243 of 8000)
        of rejections          0.580  (2243 of 3866)
        of zero bounds         0.392  (2243 of 5729)

    Claim 2. Disagreements with the pooled z test over every table.
          sizes  tables   Mee    MN
        30/30       961     0     0
        40/25      1066     0     2
        10/10       121     0     0
        20/20       441     0     0
        50/50      2601     0     4
        20/60      1281     0     4
        60/90      5551     0     8
       100/100    10201     0     8
            all   22223     0    26

                     setting | Mee cover  MN cover      gap | width ratio MN/Mee
        40/40   p=0.60/0.40 |    0.9483    0.9483  +0.0000 |             1.0060
        40/40   p=0.90/0.80 |    0.9483    0.9483  +0.0000 |             1.0068
        30/90   p=0.85/0.75 |    0.9506    0.9525  +0.0019 |             1.0044
        25/60   p=0.50/0.50 |    0.9493    0.9493  +0.0000 |             1.0055
       100/100  p=0.95/0.90 |    0.9501    0.9501  +0.0000 |             1.0028

    total runtime 172 s

Run it with::

    python examples/compare_docstring_claims_study.py
"""

from __future__ import annotations

import math
import sys
import time

import numpy as np
import scipy
from scipy import optimize, stats

import evalaudit
from evalaudit import compare_independent

# The private functions whose behaviour the docstrings describe, and the
# parts of _wilcoxon that the copy here is built from.
from evalaudit.compare import (
    _paired_minimum,
    _score_diff_stat,
    _signed_rank_ci,
    _signed_rank_is_exact,
    _tie_correction,
    _walsh_averages,
    _wilcoxon,
)

SEED = 20
Z = stats.norm.ppf(0.975)

# n, pass rate of A, pass rate of B, latent correlation. The eight settings
# of examples/interval_method_study.py.
PAIRED_SETTINGS = [
    (100, 0.75, 0.60, 0.5),
    (100, 0.75, 0.60, 0.8),
    (50, 0.75, 0.60, 0.7),
    (30, 0.70, 0.50, 0.6),
    (200, 0.90, 0.85, 0.7),
    (100, 0.95, 0.90, 0.8),
    (100, 0.50, 0.50, 0.7),
    (40, 0.60, 0.60, 0.5),
]

SWEEP_SIZES = [(30, 30), (40, 25), (10, 10), (20, 20), (50, 50), (20, 60),
               (60, 90), (100, 100)]

EXACT_SETTINGS = [
    (40, 40, 0.6, 0.4), (40, 40, 0.9, 0.8), (30, 90, 0.85, 0.75),
    (25, 60, 0.5, 0.5), (100, 100, 0.95, 0.9),
]


# --------------------------------------------------------------------------
# Claim 1
# --------------------------------------------------------------------------

def paired_binary(rng, n, p_a, p_b, corr):
    shared = rng.normal(size=n)
    a = np.sqrt(corr) * shared + np.sqrt(1 - corr) * rng.normal(size=n)
    b = np.sqrt(corr) * shared + np.sqrt(1 - corr) * rng.normal(size=n)
    return ((a < stats.norm.ppf(p_a)).astype(float),
            (b < stats.norm.ppf(p_b)).astype(float))


def signed_rank(x, y):
    """The bounds and p-value _wilcoxon gives, at any number of items.

    0/1 scores differ by exactly -1, 0 or 1, so rounding plays no part."""
    d = x - y
    d = d[d != 0]
    exact = _signed_rank_is_exact(d)
    p_value = float(
        stats.wilcoxon(d, method="exact" if exact else "approx").pvalue
    )
    low, high = _signed_rank_ci(
        _walsh_averages(d), d.size, 0.95, exact,
        0.0 if exact else _tie_correction(d),
    )
    return low, high, p_value


def claim_one(per_setting: int) -> None:
    rng = np.random.default_rng(SEED)
    total = contradicts = zero_and_reject = rejects = skipped = on_zero_n = 0
    for n, p_a, p_b, corr in PAIRED_SETTINGS:
        for _ in range(per_setting):
            x, y = paired_binary(rng, n, p_a, p_b, corr)
            if np.all(x == y):
                skipped += 1
                continue
            low, high, p_value = signed_rank(x, y)
            if np.count_nonzero(x != y) >= _paired_minimum(0.95):
                r = _wilcoxon(x, y, True, 0.95)
                if (r.ci_low, r.ci_high, r.p_value) != (low, high, p_value):
                    raise AssertionError("the copy and _wilcoxon disagree")
            total += 1
            reject = p_value < 0.05
            excludes = low > 0 or high < 0
            contradicts += reject != excludes
            on_zero = low == 0 or high == 0
            zero_and_reject += on_zero and reject
            on_zero_n += on_zero
            rejects += reject
    print(
        f"  {per_setting} per setting, {total} samples scored, {skipped} with "
        f"every item tied left out"
    )
    print(f"    contradicts            {contradicts / total:.3f}  ({contradicts} of {total})")
    print(f"    zero bound and p<0.05  {zero_and_reject / total:.3f}  ({zero_and_reject} of {total})")
    print(f"    of rejections          {zero_and_reject / max(rejects, 1):.3f}  ({zero_and_reject} of {rejects})")
    print(f"    of zero bounds         {zero_and_reject / max(on_zero_n, 1):.3f}  ({zero_and_reject} of {on_zero_n})")


# --------------------------------------------------------------------------
# Claim 2
# --------------------------------------------------------------------------

def mn_interval(k1, n1, k2, n2):
    """Miettinen-Nurminen bounds. The package's score statistic divided by
    sqrt(N / (N - 1)) reaches the critical value at each bound."""
    p1, p2 = k1 / n1, k2 / n2
    factor = math.sqrt((n1 + n2) / (n1 + n2 - 1))
    d_hat = p1 - p2
    edge = 1.0 - 1e-9

    def stat(delta):
        return _score_diff_stat(p1, n1, p2, n2, delta) / factor

    if d_hat <= -edge or stat(-edge) <= Z:
        lo = -1.0
    else:
        lo = optimize.brentq(lambda d: stat(d) - Z, -edge, d_hat)
    if d_hat >= edge or stat(edge) >= -Z:
        hi = 1.0
    else:
        hi = optimize.brentq(lambda d: stat(d) + Z, d_hat, edge)
    return lo, hi


def tables(n1, n2):
    """Package Mee bounds, p-values and MN bounds for every table."""
    out = np.empty((n1 + 1, n2 + 1, 5))
    for k1 in range(n1 + 1):
        for k2 in range(n2 + 1):
            r = compare_independent([1] * k1 + [0] * (n1 - k1),
                                    [1] * k2 + [0] * (n2 - k2), method="score")
            lo, hi = mn_interval(k1, n1, k2, n2)
            out[k1, k2] = (r.ci_low, r.ci_high, r.p_value, lo, hi)
    return out


def claim_two() -> None:
    cache = {}
    n_tables = mee_dis = mn_dis = 0
    print(f"  {'sizes':>9} {'tables':>7} {'Mee':>5} {'MN':>5}")
    for n1, n2 in SWEEP_SIZES:
        t = tables(n1, n2)
        cache[(n1, n2)] = t
        reject = t[..., 2] < 0.05
        mee_excl = (t[..., 0] > 0) | (t[..., 1] < 0)
        mn_excl = (t[..., 3] > 0) | (t[..., 4] < 0)
        a = int((reject != mee_excl).sum())
        b = int((reject != mn_excl).sum())
        n_tables += reject.size
        mee_dis += a
        mn_dis += b
        print(f"  {n1:>4}/{n2:<4} {reject.size:>7} {a:>5} {b:>5}")
    print(f"  {'all':>9} {n_tables:>7} {mee_dis:>5} {mn_dis:>5}")
    print()
    print(f"  {'setting':>22} | {'Mee cover':>9} {'MN cover':>9} {'gap':>8} | "
          f"{'width ratio MN/Mee':>18}")
    for n1, n2, p1, p2 in EXACT_SETTINGS:
        t = cache.get((n1, n2))
        if t is None:
            t = tables(n1, n2)
            cache[(n1, n2)] = t
        delta = p1 - p2
        w = np.outer(stats.binom.pmf(np.arange(n1 + 1), n1, p1),
                     stats.binom.pmf(np.arange(n2 + 1), n2, p2))
        mee = float((w * ((t[..., 0] <= delta) & (delta <= t[..., 1]))).sum())
        mn = float((w * ((t[..., 3] <= delta) & (delta <= t[..., 4]))).sum())
        ratio = float((w * (t[..., 4] - t[..., 3])).sum()
                      / (w * (t[..., 1] - t[..., 0])).sum())
        print(f"  {n1:>4}/{n2:<4} p={p1:.2f}/{p2:.2f} | {mee:>9.4f} {mn:>9.4f} "
              f"{mn - mee:>+8.4f} | {ratio:>18.4f}")


def main() -> None:
    print(
        f"Python {sys.version.split()[0]}, numpy {np.__version__}, "
        f"scipy {scipy.__version__}, evalaudit {evalaudit.__version__}"
    )
    started = time.perf_counter()
    print()
    print("Claim 1. Signed-rank interval against its p-value on binary data.")
    claim_one(75)
    claim_one(1000)
    print()
    print("Claim 2. Disagreements with the pooled z test over every table.")
    claim_two()
    print()
    print(f"total runtime {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
