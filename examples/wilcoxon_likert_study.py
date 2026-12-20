"""How often the signed-rank interval and its own test disagree on ratings.

compare_paired(method="wilcoxon") reports the Hodges-Lehmann shift, an
interval from the signed-rank distribution, and the signed-rank p-value. On
continuous scores the two agreed about zero on every sample here. On a
rating scale the differences are whole numbers, many Walsh averages
land exactly on zero, and the tie-corrected test can reject while the
closed interval still has zero as an end point. This script measures how
often that happens on simulated 5-point and 7-point ratings, with
continuous scores as the control. summary() says so whenever it happens,
and this is where the rate quoted in the compare_paired docstring comes
from.

The design. Each sample is one paired eval. n is drawn from 20 to 120
items. Every item has a latent quality shared by both systems, each system
adds its own noise, and the true shift between the systems is drawn from
-0.6 to 0.6 latent standard deviations, so the samples mix null and real
effects. A rating is the latent score cut into k equal-probability bands,
k = 5 or 7. The continuous control keeps the latent score. Samples that
compare_paired refuses (fewer than three distinct differences, or too few
items that differ) are counted and left out. Everything is seeded, so a
rerun gives the same table.

Five counts are reported over the samples that were analysed. "rejects" is
p below 0.05. "test only" is p below 0.05 with an interval that includes
zero. "interval only" is the reverse. "on zero" is how many of the
disagreements had an interval end point exactly on zero. "flagged" is how
many of the disagreements carry the summary() sentence that says so.

Recorded output, evalaudit 0.7.0, numpy 2.5.2, scipy 1.18.1:

    2000 samples per scale, n from 20 to 120, 95% level.

    scale        analysed  refused  rejects  test only  interval only  on zero  flagged  of analysed  of rejects
    5-point          1999        1     1026        539              0      539      539        27.0%       52.5%
    7-point          2000        0     1077        386              0      386      386        19.3%       35.8%
    continuous       2000        0     1181          0              0        0        0         0.0%        0.0%

The verdict. On ratings the two disagree on a large share of the samples
where the test rejects, and always in the same direction. The test rejects
and the interval keeps zero as an end point. On continuous scores they
never disagree. The rate is a property of the lattice, so more items do
not remove it.
"""

import numpy as np
from scipy import stats

from evalaudit import compare_paired

SAMPLES = 2000
NOISE = 0.7


def rate_sample(rng, levels):
    n = int(rng.integers(20, 121))
    shift = float(rng.uniform(-0.6, 0.6))
    quality = rng.normal(size=n)
    a = quality + rng.normal(0.0, NOISE, n) + shift / 2
    b = quality + rng.normal(0.0, NOISE, n) - shift / 2
    if levels is None:
        return a, b
    spread = np.sqrt(1 + NOISE**2)
    cuts = stats.norm.ppf(np.arange(1, levels) / levels) * spread
    return (
        np.searchsorted(cuts, a).astype(float) + 1,
        np.searchsorted(cuts, b).astype(float) + 1,
    )


def run(levels, seed):
    rng = np.random.default_rng(seed)
    counts = dict(refused=0, analysed=0, rejects=0, test_only=0,
                  interval_only=0, on_zero=0, flagged=0)
    for _ in range(SAMPLES):
        a, b = rate_sample(rng, levels)
        try:
            r = compare_paired(a, b, method="wilcoxon")
        except ValueError:
            counts["refused"] += 1
            continue
        counts["analysed"] += 1
        rejects = r.p_value < 0.05
        excludes = not r.crosses_zero
        counts["rejects"] += rejects
        if rejects and not excludes:
            counts["test_only"] += 1
        if excludes and not rejects:
            counts["interval_only"] += 1
        if rejects != excludes and 0.0 in (r.ci_low, r.ci_high):
            counts["on_zero"] += 1
        if rejects != excludes and "disagree about zero" in r.summary():
            counts["flagged"] += 1
    return counts


def main():
    print(f"{SAMPLES} samples per scale, n from 20 to 120, 95% level.")
    print()
    print("scale        analysed  refused  rejects  test only  interval only"
          "  on zero  flagged  of analysed  of rejects")
    for name, levels, seed in (("5-point", 5, 105), ("7-point", 7, 107),
                               ("continuous", None, 100)):
        c = run(levels, seed)
        disagree = c["test_only"] + c["interval_only"]
        of_all = disagree / c["analysed"]
        of_rejects = c["test_only"] / c["rejects"] if c["rejects"] else 0.0
        print(f"{name:<12} {c['analysed']:>8} {c['refused']:>8} "
              f"{c['rejects']:>8} {c['test_only']:>10} {c['interval_only']:>14}"
              f" {c['on_zero']:>8} {c['flagged']:>8} {of_all:>12.1%}"
              f" {of_rejects:>11.1%}")


if __name__ == "__main__":
    main()
