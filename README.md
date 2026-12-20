# evalaudit

[![Tests](https://github.com/mokayahezron/evalaudit/actions/workflows/tests.yml/badge.svg)](https://github.com/mokayahezron/evalaudit/actions/workflows/tests.yml)

**Statistical validity checks for human-graded AI evaluations.**

Three experts graded 200 items. One of them disagreed with the other two on
almost everything. Nobody noticed, because nobody computed agreement. Half the items were
only graded once, so it could not have been computed anyway.

That evaluation produced a number. The number is now in a slide deck.

`evalaudit` is the set of checks that should have run first.

---

## Start here

```python
import numpy as np
import pandas as pd
from evalaudit import audit

rng = np.random.default_rng(0)

new = (rng.random(120) < 0.58).astype(int)
old = (rng.random(120) < 0.51).astype(int)

ratings = pd.DataFrame({
    "item_id": [f"i{i}" for i in range(40) for _ in range(2)],
    "rater_id": ["ana", "raj"] * 40,
    "rating": rng.integers(0, 2, 80),
})

report = audit(
    scores={"new": new, "old": old},
    ratings=ratings,
    config={"claim": "the new model is better", "seed": 0},
)
print(report.to_markdown())
```

```
# Eval audit

Claim under audit: the new model is better. 1 critical finding, 2 warnings
and 2 for context. On the critical finding this data cannot support the
conclusion as stated. That does not mean the conclusion is wrong. The pairing
of the two systems was inferred from equal length, and the margin finding
says how to confirm or override it. 3 checks could not run for lack of data.
They are listed at the end.

## Findings

### 1. [critical] The headline margin does not exclude zero

This is the margin between new and old, which is the number the claim rests
on. Difference 2.5% (95% CI: -11.6% to 16.5%, paired, n=120). The interval
includes zero, so the data cannot show that either system is better. That
does not mean the two are level. 75 of 120 items changed between systems. Do
not report a direction from this data. [...] The pairing was inferred from
equal length. Both systems scored the same number of items, so item i of one
was read as item i of the other. Equal length does not show that the items
match. Set paired=False in the config if item i of one system is not item i
of the other, or paired=True to confirm the pairing.

### 2. [warning] No effect of interest was stated, so this reports the eval's reach

Without a stated effect the audit does not know what size of difference
matters. This reports what the design could find and makes no claim about
the margin it measured. This eval ran 120 paired comparisons. At 80% power
and a 5% significance level the smallest difference it could have found is
20 points [...] Set effect_of_interest in the config to the difference the
decision turns on, and this check will say whether the eval could find it.
[...]

### 3. [warning] Rater agreement is below the working threshold

The grades under this eval reproduce less well than the 0.667 the report is
holding them to. Krippendorff's alpha -0.235 (95% CI: -0.539 to 0.057,
nominal, 40 of 40 items graded more than once). The whole interval sits
below 0.667, the conventional floor for drawing any conclusion from coded
data. [...]

### 4. [info] Score interval for new

The headline number for new, with the interval around it. 50.0% pass rate
(95% CI: 41.2% to 58.8%, n=120). [...]

### 5. [info] Score interval for old

The headline number for old, with the interval around it. 47.5% pass rate
(95% CI: 38.8% to 56.4%, n=120). [...]

## Checks that could not run

- **Judge against humans**: No judge labels supplied. Pass judge with human
  and judge label sequences for the same items [...]
- **Position bias**: No pairwise judgements supplied. Pass comparisons as a
  frame with pair_id, option_a, option_b and winner columns [...]
- **Length bias**: No judge preferences and lengths supplied. Pass judge
  with preferences and lengths for the same pairs [...]
```

Two systems, a 2.5-point margin, and forty items graded twice. The margin's
interval includes zero, the eval could find differences of about 20 points
at 80% power and not reliably less, and the graders underneath it did not
agree with each other. No `effect_of_interest` was set, so the power check
reports what the design could find and says nothing about the margin. The
two score lists have the same length and the config does not say how they
were run, so the audit compared them item by item and says that it assumed
so. The report opens with whichever of those changes the decision, and it
says out loud which checks it could not run.

Every check runs only on the data you passed. Nothing is inferred from data
that is not there.

### Paired or independent

`audit` reads two score lists of the same length as paired, item i of one
against item i of the other, unless the config says otherwise. Equal length
does not show that the items match. So when `paired` is left unset and the
lengths are equal, the compare and power findings say the pairing was
inferred, the summary says so in one sentence, and
`report.pairing_inferred` is True. Set `paired=True` to confirm it, or
`paired=False` when the two systems ran on different items. Lists of
different lengths are compared as independent groups, and `paired=True`
with them is refused.

Pairing goes by position. evalaudit does not align two pandas Series on
their index. Two Series whose indexes hold a shared label at different
positions are refused wherever they would be paired, since position would
pair different items with each other. That holds in `compare_paired`,
`cohens_kappa`, `judge_validation`, `length_bias` and `audit`. The message
names the first mismatch and says how to line the two up. A Series beside a
list or an array pairs by position with no check. Sort both by index, or
pass arrays in the order you mean.

### Naming the winner

To have the audit check which way the margin points, set `claimed_winner`
to the system the claim says is better. Higher scores are read as better.

```python
from evalaudit import audit

report = audit(
    scores={"new": [0] * 80 + [1] * 20, "old": [0] * 20 + [1] * 80},
    config={
        "claim": "new is better than old",
        "claimed_winner": "new",
        "paired": False,
        "effect_of_interest": 0.1,
        "seed": 0,
    },
)
print(report.summary())
```

```
Claim under audit: new is better than old. 1 critical finding, 0 warnings
and 3 for context. On the critical finding this data cannot support the
conclusion as stated. The interval on the margin shows new behind, against
the claim. 4 checks could not run for lack of data. They are listed at the
end.
```

New passes 20 of 100 items and old passes 80, so the interval on the margin
sits wholly on old's side. The critical finding is titled "The headline
margin contradicts the claimed winner". Any `claim` text with
`claims_direction=True` and no `claimed_winner` gets a warning that its
direction was not checked when the margin excludes zero. The text is
displayed and never parsed, so the warning fires whatever the text says.
A claim of nothing but spaces is no claim and gets no warning. For a
metric where lower is better, pass 1 minus each 0/1 score, or the
negated score for a continuous metric.

With `claimed_winner` set, the margin finding lands in one of four states.

- **Supports.** The interval sits wholly on the claimed winner's side. The
  finding is info, titled "The headline margin supports the claimed
  winner".
- **Contradicts.** The interval sits wholly on the other side. The finding
  is critical, as above.
- **Insufficient.** The interval includes zero, or the margin is
  borderline. Both are critical, since naming a winner claims a direction.
  Borderline means the interval and the method's own test disagree about
  zero at the same level. Both are valid procedures and they can part near
  zero, so the audit settles no direction there. On two independent groups
  of 0/1 scores the score interval is borderline as well when it clears
  zero and Fisher's exact test does not reject, since the interval and its
  z test are both large-sample methods. Without a claimed winner and with
  `claims_direction=False`, a borderline margin is a warning.
- **Cannot be tested.** There is no interval at all, for example with one
  item per system. The finding is titled "The headline margin cannot be
  tested on this data", and it is critical when the claim asserts a
  direction.

The comparison summaries flag a borderline margin too. On 200 paired 0/1
items where one system won 39 and the other 23, Tango's interval runs from
0.3% to 15.7%, and `compare_paired` ends its summary with "McNemar's test
gives p=0.0568, which does not reject a difference of zero at the 5% level.
The test and the interval disagree about zero, so read the direction as
borderline until more items settle it." The signed-rank test does this
often on rating scales, since many differences tie. In
`examples/wilcoxon_likert_study.py` the test and the interval disagreed on
27.0% of samples on a 5-point scale, 19.3% on a 7-point scale and none on
continuous scores.

### The 0.667 and 0.800 lines

The agreement findings place the interval on alpha against 0.667 and 0.800.
These are conventional decision lines for drawing conclusions from coded
data, the ones Krippendorff proposed. They are not properties of the data,
and several things move them in practice.

- **Consequences.** How high the line should sit depends on what a wrong
  grade costs once the eval is used. Grades that decide which model ships
  need a higher line than grades that sort a queue for human review.
- **Sample size.** Few items graded twice give a wide interval, and a wide
  interval rarely sits wholly on one side of a line.
- **Design.** Which raters graded which items shapes what alpha can see. A
  habit two raters share never shows up as disagreement between them.
- **Missing ratings.** Alpha uses only the items graded more than once. If
  those differ from the rest, alpha says little about the rest.
- **Prevalence.** A rarely used category pulls chance-corrected agreement
  down at the same raw agreement. Two raters who agree on 90 of 100 items
  get alpha 0.801 when both categories are used equally often, and 0.447
  when one category takes 90% of the ratings.
- **Uncertainty.** A line counts as cleared only when the whole interval
  sits above it. A point estimate above 0.667 with an interval reaching
  below it has not cleared 0.667.
- **Chance correction.** Cohen's kappa and alpha correct for chance in
  slightly different ways. On the balanced example above kappa is 0.800 and
  alpha 0.801, so a result close to a line can fall either side of it
  depending on the statistic.
- **Undefined statistics.** When every rating that could be compared is the
  same, alpha is undefined. That is not perfect agreement, and it sits on
  neither side of either line.

`agreement_threshold` and `judge_threshold` set the line the audit holds
the grades and the judge to. Both default to 0.667. When one is set to
something else, the finding names the line it used and says where that
line sits against 0.667 and 0.800, and the module summary inside the
finding still reads the interval against the conventional lines. Both are
read the way `confidence` is, so `np.float32(0.667)` is the 0.667 line and
`Decimal("0.7")` is 0.7. A string such as "0.7" is refused.

With slices, the slice `judge_validation` names is held to
`judge_threshold` too. Unless its own interval sits wholly above that line,
the judge finding is critical and says where the whole eval sits against
the line. A named slice that clears the line gives a pass, and the finding
says the slice trails the rest. Only the named slice is read against the
line.

`level` is the measurement level of the rater ratings, and `judge_level` is
the level of the human and judge labels in the judge check. It defaults to
`level`. Set them apart when the ratings are numeric grades and the judge
labels are words, for example `level="ordinal"` and
`judge_level="nominal"`.

### Seeds

The bootstrap intervals draw fresh resamples on every run unless `seed` is
set. Run without one, the Start-here audit above gave an interval on alpha
whose upper bound read 0.061 on one run and 0.057 on another. When a bound
sits close to a line, a rerun can put it on the other side, and the finding
moves with it. Pass `seed` in the config for a report that reproduces.
`audit` takes a whole number or None, and refuses a numpy `Generator`,
`SeedSequence` or `BitGenerator`. The report keeps its seed in its config,
and a whole number there can be passed back in to run it again. The module
functions take all three. A bad seed or confidence gets the same message
from `audit` as from the modules.

### Too little data

Some data are valid and still too thin for a method. A bootstrap needs at
least two observations and at least two distinct values, since otherwise
every resample is the same data and the interval says nothing about
sampling error. Several checks need more than that before they can give an
answer at all.

- **Paired intervals.** The bootstrap and signed-rank intervals in
  `compare_paired`, which `auto` picks for continuous scores, need a
  minimum number of items on which the two systems differ. It is 6 at 95%
  confidence, 5 at 90% and 8 at 99%. Items that tie carry no sign. With
  fewer that differ, a test that flips the sign of each difference cannot
  reach a p-value below 1 minus the confidence, which is what rejecting
  takes. On 0/1 scores `auto` picks McNemar's test and Tango's interval,
  which have no such floor.
- **Independent intervals.** The bootstrap in `compare_independent`, which
  `auto` picks for continuous scores, needs groups large enough for a
  permutation test of the difference to reach that level. At 95% the
  smallest accepted sizes are 4 and 4, 3 and 5, and 2 and 8. At 90%
  groups of 3 and 3 reach p=0.1 at best, which does not reject, so they
  are refused. Welch's interval and the score interval have no such floor.
  A winner the score interval names on 0/1 scores is checked against
  Fisher's exact test, and the smallest groups on which that test can
  reject at 95% are 3 and 4, 2 and 5, and 1 and 20. With groups smaller
  than these, the summary calls any direction the interval gives
  borderline.
- **Position.** `position_bias` needs at least 6 decisive judgements at 95%,
  5 at 90% and 8 at 99%, or as many flips when each pair runs in both
  orders. Each pair counts once, so 5 pairs judged eight times each still
  give 5 judgements. With fewer, a judge that picked the same position every
  time would not clear chance, so the summary says the check could not test
  position. `audit` reads the flips the same way. With 5 flips among 40
  pairs run both ways, it says the direction of the flips could not be
  tested, and counts the check as one that could not give an answer.
- **Length.** A length fit that splits the pairs with none out of order
  counts only when a judge that ignores length would split them that cleanly
  with a chance of at most 1 minus the confidence. Five pairs never give
  less than p=0.2000, so `audit` says the length check could not be made. A
  fitted slope is tested with the likelihood ratio test, which runs liberal
  on few pairs. In `examples/length_bias_study.py` a judge that ignores
  length was flagged on 9.1% of datasets at 10 pairs and 6.9% at 20, where
  5% is the target.
- **Slices.** `judge_validation` names a slice only when it holds at least
  30 items. A thinner slice whose interval sits below the overall one is
  called provisional, and `audit` gives a warning in place of the critical
  finding.
- **Pairwise.** `bradley_terry` gives intervals only when at least 6 items
  carry a decisive result at 95%, 5 at 90% and 8 at 99%. With fewer it
  returns the ratings with no interval and calls no pair separable.
- **Resamples in `audit`.** `n_boot` must be 0, for no interval, or at
  least 2 / (1 - confidence) rounded up. That is 40 at 95%, 20 at 90% and
  2000 at 99.9%. Fewer leave less than one resample in each tail, so each
  bound is just the most extreme resample drawn. The score, comparison,
  agreement, judge and Bradley-Terry functions take smaller counts and add
  a sentence saying the bounds do not estimate the interval. With
  `n_boot=1`, `bradley_terry` gives no interval, since a percentile interval
  needs at least two resamples.

The minimums refuse samples on which the interval cannot work. They do not
make small samples accurate. In `examples/small_sample_bootstrap_study.py`,
4,000 samples per size with no difference at all, the 95% paired bootstrap
still excluded zero on 13.6% of samples at 6 items, 9.6% at 12 and 7.0% at
20, against a nominal 5%. Independent groups of 4 and 4 excluded it on
14.4%, and groups of 2 and 8 on 23.9%. Groups of 2 and 7, which are
refused, gave about the same rate as 2 and 8. A group of 2 is accepted
beside 8 and still clears zero on about a quarter of samples, so treat a
margin from a group that small with care.

The bootstrap interval on one system's mean, which `score_ci` gives for
scores that are not 0/1, runs too narrow on few scores. In the same study
the 95% interval held the true mean of normal scores on 49.2% of samples at
2 scores, 75.5% at 3, 85.4% at 6, 89.4% at 10, 92.1% at 20 and 93.5% at 50.
On skewed, exponential scores it held the mean on 46.2%, 70.3%, 81.5%,
85.9%, 89.8% and 93.0%. Below 20 scores the summary says so.

The module functions refuse thin data with `InsufficientDataError`, a
subclass of `ValueError`, and the message says what to do instead. `audit`
catches it and turns it into a finding that cannot read as a pass, such as
"The headline margin cannot be tested on this data". The report counts
those checks among the ones that had data and could not give an answer.

An interval with no width is no pass on its own. When no item shows any
disagreement, every resample gives alpha 1.000 and the interval measures
nothing. At the nominal level `audit` then reads a lower bound on alpha in
its place. It takes the exact one-sided Clopper-Pearson upper bound on the
share of items that disagree, and assumes every rating on each of those
items is a different label, so a label nobody used on the agreeing items
is covered. It also assumes those items carry no more ratings than the
most any item in the data carries. A design that sends only contested
items to extra raters breaks that. With a third rater giving a third label
on each contested item, a perfect record passed a population whose alpha
sat 0.001 below the line on up to 6.4% of samples at 95% and a line of
0.667. A rater agreement pass on the bound says in its detail what it
assumes. Two raters
who agree on all of 100 items, half of them 1, give a bound of 0.941, and
that passes. Five agreeing items give 0.155, so the finding stays a
warning that could not give an answer and quotes the exact upper bound on
the share of items with any disagreement. When too many resamples were
undefined for an interval, the warning says the data cannot show
agreement clears the line and quotes no bound. At the ordinal and interval
levels no bound is read, because the values a perfect record shows need
not span the scale, and a perfect record there is one of those two
warnings.

The reading is not monotone in the evidence in four known cases. At the
ordinal and interval levels a perfect record cannot pass, while the same
items with one mild disagreement, such as a 1 against a 2, can pass on
their interval. One extra rating on
a single item, even one that agrees, can weaken the bound, since the bound
reads the most ratings on any item over the fewest. On 40 alternating
items graded by two raters, a third rater who agrees on one item takes the
bound from 0.857 to 0.786. With three or more ratings per item, one
disagreement can pass where the perfect record does not, since a split
that uses fewer labels than ratings, such as two against one, adds less
than the bound allows for. With three or four raters this shows at the
default settings. With two ratings per item, one disagreement can read
stronger than none, because the bootstrap at one disagreement can be
tighter than the exact bound. This is more likely at a high confidence
such as 99% than at 95%, with fewer resamples, and when the disagreement
uses a label no agreeing item uses. On 18 items graded by two raters, the
first 6 of them 1, the perfect record's bound is 0.665, short of 0.667.
With `n_boot=40` and `seed=3`, the same items with the last one split
pass on an interval from 0.751.

A value that no resample moves and that sits below the threshold reads as
below it. An estimate with no interval, because `n_boot=0` or because too
many resamples were undefined, never reads as wholly below the floor in
the report summary.

---

## Why this exists

`statsmodels` computes McNemar's test. `sklearn` computes Cohen's kappa. Several
libraries now put bootstrapped intervals on automated eval scores.

What is missing is anything built for the **human** side of evaluation: the
graders, the rubric, the LLM judge standing in for both. That is where the
expensive failures happen, and it is where almost no tooling exists.

Every function returns an object with a `.summary()`. The numbers are the
input to the audit. The sentence is the output.

Two rules the library follows throughout:

- **Never report a bare p-value.** Always an effect size and an interval.
- **State what the data cannot support**, not only what it can.

---

## What it checks

| Module | Question |
|---|---|
| `agreement` | Do your graders agree? How far does agreement move when each grader is left out? Which items are ambiguous rather than hard? |
| `judge` | Does your LLM judge track your humans, and on which slices does it stop? Does it agree with a human as well as a second human does? Is it biased by position or length? |
| `pairwise` | On a blind pairwise leaderboard, which pairs of models are actually separable and how many are not? Do the Elo gaps survive their intervals? |
| `power` | Could this many comparisons ever have detected the effect you care about? |
| `scores` | Is there an interval around your headline number, and how wide? |
| `compare` | Does the margin between two systems survive a paired test? |
| `audit` | Everything except `pairwise`, as a report ranked by what changes the conclusion. |

`audit` is the deliverable. It runs seven checks drawn from five of these
modules and orders what it finds by what changes the conclusion. `judge`
supplies three of the seven, since judge-human agreement, position bias and
length bias are separate findings. Each of those five modules also stands
alone when you want a single number instead of a report.

`pairwise` runs on its own. A leaderboard is a different question from a
single eval and arrives as a different frame, one row per comparison rather
than one row per graded item, so it is not folded into the report.

Agreement, judge and pairwise are where human-graded evaluation goes wrong.
Scores, compare and power are the foundation those three stand on.

---

## Status

All seven modules are implemented. CI runs the suite on Python 3.9, 3.11 and
3.12 on Ubuntu, including the checks that pin results against outside
implementations. On 3.9 the `choix` checks skip, since `choix` needs Python
3.10. The examples below are run there too, so what they print here is what
they print for you.

### What `scores` answers

```python
from evalaudit import score_ci

wins = [1] * 58 + [0] * 42
print(score_ci(wins).summary())
```

```
58.0% pass rate (95% CI: 48.2% to 67.2%, n=100). The interval spans
19 points. To compare this score with another, read the interval on the
difference, which compare_paired and compare_independent report. Two score
intervals that overlap do not show the systems are level.
```

The interval crosses 50%. On this data the new model might be worse than the
old one. That evaluation cannot support the decision being made with it.

### What `power` answers

```python
from evalaudit import detectable_effect

print(detectable_effect(500, discordance_rate=12 / 500).summary())
```

```
This eval ran 500 paired comparisons. At 80% power and a 5% significance
level the smallest difference it could have found is 1.9 points [...] At a
2.4% discordance rate that is about 12 discordant pairs, and McNemar reads
only those. The rest of the items agree across both systems and carry no
information about which one is better.
```

Paired binary power runs on the discordance rate, not on the item count and
not on the pass rate. An eval with 500 items and 12 discordant pairs carries
the information of a 12-item study. When the rate is not supplied, 0.3
stands in and the summary says so rather than assuming it quietly. `audit`
never calls an eval large enough on that assumed rate.

On an independent design the smallest difference an eval can find depends
on its direction, since a pass rate near 0% or 100% varies less than one
near 50%. `detectable_effect(400, baseline=0.10, paired=False)` reports the
smaller of the two, a drop of 6.9 points, and says the smallest rise it
could have found is 10 points. The `rise` and `drop` fields hold both. In
`audit`, an effect of interest is out of reach only when no number of items
could find it. On a paired design that means an effect above a discordance
rate that was supplied or assumed. On an independent design it means an
effect that fits neither as a rise nor as a drop from the baseline. An
effect within float64 rounding of either limit, such as `0.1 + 0.2` beside a
rate of 0.3, counts as within it. A discordance rate measured from the
scores is an estimate, so an effect above it gets the usual power finding,
with the rate's exact upper bound.

The shipped paired test needs a minimum number of discordant pairs before it
can reject at all, 6 at a 5% level and 8 at 1%. `min_sample_size` never
returns fewer pairs, and `detectable_effect` reports no difference in reach
below that count. Below about a dozen pairs the normal approximation can be
far off either way. `min_sample_size(0.9, discordance_rate=0.9)` returns 6
pairs, and the exact test has 53% power there against the 80% asked for.
`min_sample_size(0.999, discordance_rate=1.0)` also returns 6 pairs, and
there the exact test has 99.7% power. The summary says so when that applies.
`audit` checks its power finding against the shipped test. On a paired
design it calls an eval large enough only where McNemar's test as
`compare_paired` runs it reaches the power at the effect, summed over the
tables the eval could produce. A power within 1e-9 of the target is worked
out again in exact arithmetic, so a tie reaches the target and a shortfall
of any size does not. The exact sum runs up to 3,000 pairs, for a rate and
an effect of at least 1e-28. Past that the float sum decides as it stands,
and it came within 5e-15 of the exact power on every setting checked. On an
independent design the baseline is the reference system's measured pass
rate, also at 0% and at 100%. A 0% baseline leaves room only for a rise
and a 100% baseline only for a drop.

### What `pairwise` answers

```python
import numpy as np
import pandas as pd
from evalaudit import bradley_terry

rng = np.random.default_rng(0)
models = ["m1", "m2", "m3", "m4", "m5", "m6"]
strength = dict(zip(models, [0.55, 0.35, 0.15, -0.05, -0.30, -0.70]))

rows = []
for i, first in enumerate(models):
    for second in models[i + 1:]:
        p = 1 / (1 + np.exp(-(strength[first] - strength[second])))
        for _ in range(40):
            rows.append((first, second, first if rng.random() < p else second))

comparisons = pd.DataFrame(rows, columns=["model_a", "model_b", "winner"])
comparisons["item_id"] = [f"q{i}" for i in range(len(rows))]

print(bradley_terry(comparisons, seed=0).summary())
```

```
Bradley-Terry ratings for 6 models from 600 comparisons (ties split). 7 of
15 pairs are separable at 95%, meaning the interval on the gap between the
two ratings excludes zero. Each pair's interval is read on its own, so
across 15 pairs some separations can come from chance. For the other 8
pairs the interval includes zero, so this data does not establish an order
for those pairs in either direction. [...] Ratings are anchored on m1 at 0.
Only differences between models mean anything [...]
```

Six models make fifteen pairs. Six hundred comparisons separate seven of
them. Five are the weakest model against each of the others, and the other
two put m1 and m2 above m5. No pair among the top four separates, and the
fit even rates m4 above m3, the reverse of the strengths the data was drawn
from. A published board would still print all six in a line, one through
six, and readers would take that order seriously.

`result.pairs` lists all fifteen pairs with the interval on each gap, so the
eight that do not separate can be read as well as counted.

The bootstrap behind those intervals resamples items, taking every comparison
made on one prompt together, because judgements of the same prompt move
together. Versions before 0.3.0 resampled single comparisons. On simulated
data shaped like MT-Bench, 2,575 comparisons over 80 prompts, that covered
88% where 95% was claimed once prompts shifted model strength by a spread of
0.5 on the log-odds scale, and 80% at a spread of 1.0.
`examples/pairwise_cluster_study.py` has the full table. Pass
`resample="comparisons"` to get the ratings and rating intervals an older
version gave on the same data and seed. Separability still follows the rule
above, so the count of separable pairs can differ.

`to_elo` puts the same fit on the 400-point scale people expect and carries
the intervals across with it. Leaderboards publish Elo without intervals,
which is how a 12-point gap gets read as a ranking.

Two shapes of data get no ratings at all rather than numbers that look like
a ranking. Models that split into groups which never met have no common
scale, and a model that never lost has no finite rating. Both are refused
and named. A fit that has not settled within its step limit gets no ratings
either, and its `converged` field is False.

---

## Coverage

A statistics package earns trust by showing its intervals cover at the rate
they claim. Generate datasets with a known truth, then confirm the 95%
interval contains it about 95% of the time. Where every possible dataset can
be listed, the coverage can be worked out exactly instead, with no
simulation error.

The package builds twenty intervals, and seventeen of them have a coverage
test. Fifteen are tested by simulation, on 120 to 10,000 simulated datasets
per test. They are the Wilson, bootstrap and Student-t intervals on a single
score, the Tango, bootstrap and Hodges-Lehmann intervals on a paired
difference, the two-sample bootstrap and Welch's interval in
`compare_independent`, the bootstrap intervals on Krippendorff's alpha, on
Cohen's and Fleiss' kappa and on judge-human alpha, the interval on the
judge preference model in `length_bias`, and the Bradley-Terry intervals on
each rating and on each gap between two ratings. The gap interval is tested
on data where comparisons made on the same prompt move together, which is
the case its item bootstrap is for.

Two more are tested exactly, by listing every possible count or table and
checking each bound against the method's own definition. They are the score
interval for two independent proportions in `compare_independent` and the
Clopper-Pearson interval in `position_bias`, which covered at least 95% at
every rate tried. The Wilson interval on a single score is tested that way
as well.

The other three have no coverage test. They are the Wilson interval on the
consistency rate in `position_bias`, the interval on the disagreement model
in `length_bias`, and the interval `judge_validation` puts on judge-human
minus human-human alpha when it is given a human baseline. The first is
matched against `statsmodels`. The second is matched against a profile
likelihood search written with `scipy.optimize` in the tests, and its slope
and p-value against `statsmodels`. The third is matched against a separate
implementation in the tests and against the MT-Bench figures in
`analysis/mt-bench.md`.

Reference checks back up many of the seventeen as well, which is the sharper
test where one exists. The Student-t interval is matched against `scipy`,
and Welch's interval against `statsmodels`. Both logistic intervals in
`length_bias` are matched against a profile likelihood search written with
`scipy.optimize`, and their slopes and p-values against `statsmodels`. The
Tango and score intervals are checked against a constrained maximum
likelihood fit found by brute force. The score interval is also swept
against its own p-value over every table at two group sizes, since that
interval is the test inverted and the two must never disagree about zero.
The Clopper-Pearson interval is swept against its exact binomial p-value
over every count up to 30 for the same reason. The kappa intervals are
matched against a slow loop over the same resamples that computes each kappa
with `statsmodels`.

Each simulation test passes when its coverage lands in a band worked out
from binomial arithmetic. A correct interval on a fresh seed falls outside
most of these bands about once in a thousand runs. A few tests keep an edge
from an older, tighter band, and there it happens up to about 2.6% of the
time. Each test's docstring shows the arithmetic and how often the test
would catch an interval that is off by 1.5 or 3 points. Some cannot reliably
catch an interval that is off by 1.5 points. The tests that run a few
hundred datasets are among them, and so is the `length_bias` test, which
would catch such an interval a little under half the time. The exact tests
catch any departure from the definition.

The longer runs in `examples/coverage_validation_study.py` put the bootstrap
intervals between 92.8% and 95.5%. Most sit a little under 95%, and the
lowest is the two-sample bootstrap on skewed scores, described below. Those
runs use 80 scores for the interval on one mean. On fewer it covers less,
down to about half the time on 2 scores, as the section on too little data
says. The same runs put the profile likelihood interval in `length_bias` at
95.37% with 200 pairs and 94.30% with 60. In
`examples/length_bias_study.py`, with 10,000 datasets per size, it covered
between 93.3% and 95.2% from 10 to 200 pairs.

Agreement intervals on few items cover less than they claim.
`examples/small_n_agreement_coverage_study.py` ran 4,000 samples per size
at 95% and counted a sample with no interval as a miss. The interval on
Cohen's kappa covered 42.5% at 10 items, 81.3% at 20, 90.5% at 30, 92.5% at
40 and 94.0% at 60. Krippendorff's alpha with two raters covered 42.2%,
80.9%, 90.4%, 92.9% and 93.4% at the same sizes. Judge-human alpha covered
81.5% at 20 items and 93.0% at 40. Fleiss' kappa with three raters covered
83.3% at 10 items, 92.3% at 20 and 94.3% at 30. At 20 items 9% of samples
had no interval, and the true value sat below the lower bound in about 5.5%
of samples, where 2.5% is the target. So a lower bound from fewer than
about 40 items reads as more reassuring than the data support. Two coverage
tests check the 20-item figures for kappa and alpha. Their bands are wide,
so they would catch a 3-point shift in kappa's coverage about 44% of the
time and in alpha's under 10%. A kappa on a single item comes back with no
interval, and it is no reliability estimate.

The Bradley-Terry gap intervals are pointwise. Each is a 95% interval on its
own pair, with no adjustment for how many pairs there are, so the count of
separable pairs carries no guarantee for the board as a whole. In
simulations with six models, the intervals covered their own true gaps
93.9% to 94.9% of the time, averaged over the fifteen pairs, close to the
95% claimed. The fifteen intervals
covered all at once in only 57% to 63% of simulated benchmarks. When all six
models were equally strong, at least one pair came out separable in 38% to
43% of benchmarks. That held at 150, 600 and 3,000 comparisons, with
balanced or unbalanced counts per pair, and with prompts that shift model
strength. More comparisons do not lower it, because each of the fifteen
pairs keeps its own 5% chance. When the models really differed, a pair
separated in the wrong direction in 3.4% of benchmarks at 150 comparisons
and at most 1.3% at 600 or more. So one separable pair on a board where
nothing else separates is weak evidence. The package builds no
simultaneous interval. `examples/simultaneous_coverage_study.py` reproduces
these figures.

Few items make the intervals narrow as well. The item bootstrap resamples
prompts, so the number of prompts is the sample size however many judgements
each holds, and the summary says how many there were. With fewer than 6
items that carry a decisive result, the 95% minimum, `bradley_terry` returns
the ratings with no interval and calls no pair separable. Just above the
minimum the intervals still run narrow. With four equally strong models and
every pair judged once on every item, 10.5% of pairs separated at 6 items,
7.8% at 12 and 6.0% at 40, where 5% is the target.
`examples/pairwise_few_items_study.py` has the full table.

The rule that names a slice in `judge_validation` reads each slice's own
interval against the overall one, with no adjustment for how many slices
there are. In simulations where the judge was equally accurate on every
item, so every slice named was a false one, an 85% accurate judge had a
slice named in 0.2% of evals at 5 slices of 30 items and 2.2% at 10. That
rose to 9.3% at 20 slices and 28.4% at 40, and 100 items in each of 40
slices still gave 27.2%. One label four times as common as the other gave
6.8% at 10 slices.
A slice needs 30 items to be named. A thinner slice below the overall
interval gets a provisional warning instead, and by chance that came up in
86.8% of evals at 40 slices of 5. `examples/slice_naming_study.py`
reproduces these figures.

The two-sample bootstrap in `compare_independent` is also checked against a
reference. Its bounds are matched against a separate implementation in the
tests and checked against Welch's interval on a large normal sample. Its
coverage falls short on skewed data, and this is the place to say so rather
than leave you to find out. On normal scores with groups of 30 and 90 the 95%
interval covered 94.1% of 1,000 runs and 94.1% of 5,000. On exponential scores
it covered 92.6% of 5,000 runs with groups of 25 and 60, 93.0% with 40 and
120, and 94.5% with 100 and 300. Each 5,000-run figure has a Monte Carlo
standard error between 0.3 and 0.4 points. The figures for 25 and 60 and for
40 and 120 sit clearly below 95%. If your scores are skewed and your groups
are small, read the interval as somewhat too narrow. The test on skewed data
guards against this getting worse. It does not show the interval covers at
95%. `examples/independent_bootstrap_coverage_study.py` reproduces these
figures.

Those tests run in CI and you can read them in `tests/`.

---

## Related

[`promptstats`](https://pypi.org/project/promptstats/) covers the automated
side well: prompt sensitivity, model comparison across prompt variations,
bootstrapped intervals on benchmark scores. If your evaluation has no human
graders in it, start there.

---

## Install

```bash
pip install evalaudit
```

Python 3.9+, numpy, scipy, pandas. Nothing else.

Upgrading from an earlier version? The
[changelog](https://github.com/mokayahezron/evalaudit/blob/main/CHANGELOG.md)
lists every change a caller can see and marks the breaking ones.
0.3.0, 0.4.0, 0.5.0, 0.6.0 and 0.7.0 each change what some calls return or
print, so read the changelog before upgrading.

To run the tests from a clone, install the dev extra with
`pip install -e ".[dev]"` and run `pytest -q`. The dev extra installs the
outside implementations the tests check results against, which are
`statsmodels`, `krippendorff`, `choix` and the CommonMark parser
`markdown-it-py`. The package never imports them. The extra also includes
`pytest-cov`, so `pytest -q --cov=evalaudit --cov-branch` reports line and
branch coverage of the code. CI runs the tests without it.
`tests/test_packaging.py` checks which files the sdist and the wheel take.
Two of its tests build both archives and skip unless hatchling is
installed, so install hatchling to run them before a release.

[What MT-Bench establishes, and what it does not](analysis/mt-bench.md)
runs these checks over the public MT-Bench human judgements, on the
leaderboard and on the GPT-4 judge against the humans it stands in for.
The scripts behind every number in it are in [`analysis/`](analysis/).

---

## Who wrote this

I'm Hezron Mokaya, a statistician. I have spent years on the task and
QA side of expert AI evaluation. I
graded, and I ran quality control on other people's grading. I did not design
the benchmarks.

This package is the work I do for clients, published in the open. I audit AI
evaluations for statistical validity: rater agreement, pairwise comparison,
judge validation, and whether the numbers in a report support the claim being
made from them.

If you have an eval you are about to publish, act on, or defend, I take that
work.

ondibahezron@gmail.com

---

## Licence

MIT.
