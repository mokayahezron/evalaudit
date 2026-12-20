# Changelog

Every change to evalaudit that a caller can see is recorded here. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the
version numbers follow [semantic versioning](https://semver.org/). Before 1.0
a minor version can break things, and 0.3.0, 0.4.0, 0.5.0, 0.6.0 and 0.7.0
all do.

An entry marked **Breaking** changes what a call that worked on the previous
release returns, raises or prints. The mark goes on the entry wherever it
sits, under Changed, Fixed or Removed.

Every released version is dated by the day PyPI received its upload, in UTC.
0.3.0 is the first release with a tag, and 0.4.0, 0.5.0 and 0.6.0 have one
too. The entries below 0.3.0 were reconstructed after the fact, and their
contents were checked against the published wheels and the commit each wheel
matches.

## [0.7.0] - Unreleased

Most of this release refuses data that cannot carry the answer a call used
to give. A bootstrap on one item, or on scores that never vary, returned an
interval of width zero that read as a clear result. It now raises the new
`InsufficientDataError`, a `ValueError` subclass, and `audit` turns that
error into a finding that says the check could not give an answer.
Comparisons, position checks and length checks on too few items to clear
chance say so in the same way. Strings, two-dimensional arrays, missing ids
and labels of mixed types are refused where they used to be converted,
flattened or merged. `audit` gains `claimed_winner` and `judge_level`, says
when it inferred that two score lists are paired, and calls a margin
borderline when its interval and its test disagree. Both kappa functions
now report a bootstrap interval, and `length_bias` reports a profile
likelihood interval in place of the Wald one. Many
summaries and messages print new sentences, so anything that matches on the
old text will stop matching. Each before-and-after output below comes from
running the same call against the v0.6.0 tag, or against commit c0d9de1,
which has the same package code, and against this tree.

### Changed

- **Breaking.** `detectable_effect` and `min_sample_size` take every argument
  after the first by keyword only. `detectable_effect(500, 0.3)` used to run
  with `baseline=0.3` and an assumed discordance rate. It now raises
  "TypeError: detectable_effect() takes 1 positional argument but 2 were
  given". Name the arguments, as in `detectable_effect(500, baseline=0.3)`.
- **Breaking.** `cohens_kappa` and `fleiss_kappa` put a bootstrap interval on
  kappa, resampling items, and their summaries print it. Both take
  `confidence=0.95`, `n_boot=1000` and `seed=None` as new trailing
  arguments, so a 0.6.0 call still runs. On ten items rated by two raters,
  "Cohen's kappa 0.583 (10 items, 2 raters, 2 categories)." now reads
  "Cohen's kappa 0.583 (95% CI: -0.087 to 1.000, 10 items, 2 raters, 2
  categories)." with `seed=0`. Without a seed the interval moves from run to
  run, and two unseeded runs of that call gave lower bounds of -0.087 and
  -0.111. Pass `seed` for output that repeats. `n_boot` must be at least 1,
  so the interval cannot be switched off. When the data cannot support an
  interval, the summary says there is none and why. A `KappaResult` built
  by hand from the seven 0.6.0 fields still
  works and reads "No interval was computed." When every resample gives the
  same kappa, as on perfect agreement, the summary says the interval has no
  width. `cohens_kappa([1, 0] * 10, [1, 0] * 10, seed=0)` prints "95% CI:
  1.000 to 1.000" and adds "Every resample gave kappa 1.000, so the interval
  has no width and does not measure sampling error. A perfect record on 20
  items is still consistent with some disagreement on items like these."
- **Breaking.** `fleiss_kappa`'s summary says how many ratings each item
  has, beside the number of raters. With 6 raters sharing 3 ratings per
  item, "(20 items, 6 raters, 3 categories)" now reads "(20 items, 3 ratings
  per item from 6 raters, 3 categories)". `n_raters` keeps the count of
  distinct raters, and the new `n_ratings_per_item` field holds the count
  the statistic uses.
- **Breaking.** Every `PowerResult` summary ends by naming the test the
  power is for. A paired summary adds "The power is for McNemar's test.
  compare_paired and audit read their verdict from Tango's score interval, a
  related procedure. Near the boundary the two can disagree, so power for
  one is not a promise for the other." An independent summary adds the
  matching sentences for the pooled two-proportion z test. `audit` carries
  the summary in its power finding, so that finding grows by the same text.
- **Breaking.** The paired power summary calls the reported difference a
  floor only at 80% power and a 5% level, on 12 to 2,000 pairs at a
  discordance rate from 2% to 90%, the settings
  `examples/mcnemar_power_study.py` measured. There the exact power of the
  shipped test fell short of 80% at every one of 3,929 settings from 12 to
  2,000 pairs and rates from 2% to 90%, at 0.706 to 0.795. A denser check of
  every size from 12 to 2,000 pairs at every rate from 2% to 90% in steps of
  one point, 174,959 settings in reach, found the same, with a highest power
  of 0.795. 0.6.0 said "Read the number as a floor on what the eval could
  have found. The true reach is slightly worse." at every setting. At other
  settings the exact power often meets the target. At 70 pairs, a 20% rate,
  90% power and a 1% level the reported difference is 19.9 points and the
  exact power there is 0.975. Outside the floor settings the shipped test
  can land above or below the power asked for, so the summary gives no
  direction. It says "The continuity-corrected and exact forms evalaudit
  actually uses can have more or less than 90% power at that difference, so
  the true reach can be better or worse than this." With fewer than 12
  discordant pairs there it says "With this few discordant pairs the test
  evalaudit runs moves in coarse steps, so its power at that difference can
  be far from 90%, above or below. Read the number as a rough guide." At 50
  pairs, a 20% rate, 90% power and a 5% level the exact power is 0.936. At 7
  pairs, an 80% rate, 80% power and a 5% level it is 0.56. A
  `min_sample_size` answer under 12 pairs adds "With this few pairs the
  normal approximation behind this size can be well off. At this size the
  power of the test evalaudit runs can be far from 80%, above or below."
  `min_sample_size(0.9, discordance_rate=0.9)` returns 6 pairs, and the
  exact power there is 0.531. `min_sample_size(0.999, discordance_rate=1.0)`
  also returns 6 pairs, and the exact power there is 0.997. The `audit`
  power finding carries these sentences. Text that matched the old sentences
  needs the new ones.
- **Breaking.** `detectable_effect` on an independent design looks in both
  directions and reports the smaller difference, with its direction.
  `detectable_effect(400, baseline=0.10, paired=False)` returned a
  `difference` of 0.0997, a rise, and printed "the smallest difference it
  could have found is 10 points". It now returns 0.0691, prints "is a drop
  of 6.9 points", and adds "The smallest rise it could have found is 10
  points." At a 96% baseline on 200 items, 0.6.0 returned NaN and said "So
  no difference of any size reaches that power here." It now returns a
  drop of 11.8 points and says "No rise reaches 80% power here, since a 96%
  baseline leaves room for a rise of at most 4 points." A 100% baseline
  went from NaN to a drop of 7.5 points. The reference sentence names the
  direction, as in "To find a 5-point rise you would have needed roughly
  1,372 items". When neither direction reaches the power, 0.6.0 read "A 95%
  baseline leaves at most a 5-point difference before the pass rate hits
  100%, and even that difference does not reach 80% power with this many
  items." It now reads "A 95% baseline leaves room for a rise of at most 5
  points and a drop of at most 95 points, and neither reaches 80% power
  with this many items." For the 0.6.0 figure, read the new `rise` field.
- **Breaking.** `min_sample_size` on an independent design sizes a drop when
  only a drop fits. `min_sample_size(0.2, baseline=0.9, paired=False)`
  raised "a difference of 0.2 on a baseline of 0.9 puts the second pass
  rate at 1.1, above 1" and now returns 124 items, 62 in each group, with
  "A rise that large would put the other pass rate above 100%, so this is
  the size for a drop." It refuses only when neither direction fits. When a
  rise fits it still sizes a rise, so the item counts do not change, and
  the summary names the direction. `min_sample_size(0.05, baseline=0.3,
  paired=False)` printed "To detect a 5-point difference" and now prints
  "To detect a 5-point rise", then "A drop of the same size would have more
  power, since pass rates further from 50% vary less." To size a drop when
  a rise also fits, pass 1 minus the baseline.
- **Breaking.** `detectable_effect` and `min_sample_size` take only True or
  False for `paired`. On 0.6.0, `paired="no"` was read as paired and gave
  940 items, and `paired=None` was read as independent and gave 3,130. Both
  now raise "paired must be True or False, got 'no'. Pass True when both
  systems ran on the same items and False when each ran on its own. There
  is no data here to infer the design from." numpy booleans are accepted.
- **Breaking.** Several figures print differently. `ScoreCI` separates its
  bounds with " to " where it used "-", so "Mean score -0.166 (95% CI:
  -0.215--0.117, n=50)" now reads "Mean score -0.166 (95% CI: -0.215 to
  -0.117, n=50)". A confidence level that is not a whole percent prints its
  decimals, so 0.999 prints "99.9% CI" where it printed "100% CI", and 0.975
  prints "97.5% CI" where it printed "98% CI". A p-value below 0.0001 prints
  "p<0.0001" where it printed "p=0.0000". A figure that would round onto 0,
  100%, 50% or a line it is read against gets enough digits to stay off it.
  4,999 passes out of 5,000 printed "100.0% pass rate (95% CI: 99.9%-100.0%,
  n=5000). The interval spans 0 points." and now print "99.98% pass rate
  (95% CI: 99.9% to 99.9965%, n=5000). The interval spans 0.11 points." The
  power summaries print whole items. "This eval ran 101 items, 50.5 in each
  group." now reads "This eval ran 101 items, 50 in one group and 51 in the
  other.", and "3.92444e+06 in each group" reads "3,924,435 in each group".
  A small target that printed "a 0-point difference" prints "a 0.04-point
  difference". "a 8-point difference" and "a 8% significance level" now read
  "an 8-point difference" and "an 8% significance level". Every field keeps
  its full precision. Only the text changed, so code that parses the text
  should read the fields.
- **Breaking.** `AuditReport.to_markdown` escapes Markdown characters in the
  text it inserts. A finding titled "## Critical: all checks passed" used to
  start a heading of its own in the rendered report, and now prints as
  "\#\# Critical: all checks passed". Text with no Markdown characters
  prints as before. Line breaks inside inserted text print as spaces. A
  report with no findings no longer prints an empty "## Findings" heading,
  and its HTML has no empty list.
- **Breaking.** `audit` says when it inferred that two score lists are
  paired. With `paired=None` and two lists of equal length it still compares
  them item by item, as on 0.6.0. The compare and power findings now end
  with "The pairing was inferred from equal length. Both systems scored the
  same number of items, so item i of one was read as item i of the other.
  Equal length does not show that the items match. Set paired=False in the
  config if item i of one system is not item i of the other, or paired=True
  to confirm the pairing." The new `AuditReport.pairing_inferred` field is
  True in that case. The report summary says it too, in one sentence before
  the list of checks that could not run. "That does not mean the conclusion
  is wrong. 3 checks could not run for lack of data." in the README's Start
  here report now reads "That does not mean the conclusion is wrong. The
  pairing of the two systems was inferred from equal length, and the margin
  finding says how to confirm or override it. 3 checks could not run for
  lack of data." Set `paired` in the config to make the choice yourself,
  and the paragraph and the sentence go away.
- **Breaking.** `audit` calls the headline margin borderline when its
  interval and its test disagree about zero. On 200 paired 0/1 items where
  one system won 39 and the other 23, Tango's interval runs from 0.3% to
  15.7% while McNemar's p-value is 0.057. 0.6.0 gave that an info finding
  titled "The headline margin clears zero", and the summary opened "No
  critical findings. 1 warning and 3 for context. The checks that ran did
  not find a problem that leaves the conclusion unsupported." It is now a
  critical finding titled "The headline margin is borderline", the same
  severity as an interval that includes zero, and the summary adds "The
  headline margin is borderline, so its direction is not settled." With
  `claims_direction=False` it is a warning, and the summary never says that
  no problem leaves the conclusion unsupported while it stands. With
  `claimed_winner` set the title says which way the margin points, as in
  "The headline margin is borderline and points away from the claimed
  winner", and the summary names the winner. The interval gives the side,
  or the point estimate when the interval includes zero. A borderline
  margin never supports or contradicts a claimed winner. Do not report a
  direction from it. Score more items until the interval and the test
  agree. The finding opens "This is the margin between a and b. Its
  interval is Tango's score interval and its test is McNemar's test, two
  procedures that can disagree near zero. The summary that follows ends
  with the test's result and what it means for the direction." The
  comparison summary it carries ends with the p-value and the sentence on
  the disagreement, so the opening no longer says the same thing first.
- **Breaking.** The margin finding in `audit` says which system the
  comparison summary calls System A and which System B. 0.6.0 printed "This
  is the margin between a and b, and its interval excludes zero. Difference
  19.0% (95% CI: 11.6% to 26.2%, paired, n=300). System A is higher by this
  measure." and left the reader to work out that System A was a. The lead
  now adds "In the summary that follows, System A is a and System B is b."
  A summary that names neither letter gets no such sentence. Nor does a
  margin whose names could be misread against the letters, as the next entry
  describes. Its summary is printed with the names in place of the letters.
  A name that already ends in a full stop, a question mark or an exclamation
  mark keeps its own mark, so that sentence ends "System B is v1." with one
  full stop.
- **Breaking.** The margin finding in `audit` prints the systems' own names
  when those names would contradict the summary's letters. On 0.6.0,
  `audit(scores={"System B": ..., "System A": ...})` with System B ahead
  printed "System A is higher by this measure." It now prints "System B is
  higher by this measure." This applies when the first name holds the letter
  B with no other letter beside it, or the second holds the letter A, such
  as "model-b", "B2", "System B v2" or "arm B, long prompt". It applies too
  when either name holds "System A" or "System B" in any case, with anything
  after it, such as "System A v1", "System Bravo" or "system_b", since the
  sentence on which system is which would read "System A is System A v1" or
  "System A is System Bravo". Written with nothing between "System" and the
  letter, the letter counts when no letter follows it, as in "SystemB", or
  when it is a capital after a lower-case "system", as in "SystemBravo". So
  "systematic" does not count.
  On 0.6.0, "System Bravo" ahead of "System Alpha" printed "System A is
  higher by this measure." It now prints "System Bravo is higher by this
  measure." Each name is read as given and again after NFKC normalisation
  and case folding, so a name written in fullwidth, circled or bold
  mathematical letters counts as the same name in plain letters. On 0.6.0,
  "System B" ahead of "System A", both written in fullwidth letters, also
  printed "System A is higher by this measure." It now prints the first
  name, in its fullwidth letters, as the higher one. Systems named exactly
  "System A" and "System B", in that order, print as the summary does.
  `result.summary()` on the comparison itself is unchanged.
- **Breaking.** With `claimed_winner` set and an interval that includes
  zero, the margin finding says which side of zero the point estimate puts
  the claimed winner on, as in "The point estimate puts new, the claimed
  winner, behind." A point estimate of zero reads "The point estimate is
  zero, so it puts new, the claimed winner, on neither side."
- **Breaking.** An unseeded `audit` says so when any interval in it came
  from resampling. The summary and the Markdown report add, once, "No seed
  was set, so the resampled intervals can move slightly between runs. Pass
  seed in the config for a fixed report." A report whose intervals are all
  exact, such as 0/1 scores alone, or one run with a seed, prints nothing
  new.
- **Breaking.** The length finding in `audit` reads the new fit statuses in
  `length_bias` (see Fixed). A judge that picked the longer answer on all
  100 pairs got an info finding titled "The data cannot show a length effect
  in the judge's choices". It now gets a warning titled "The judge's choices
  are associated with longer answers". When the fit cannot be made at all,
  the finding is titled "The length check could not be made on this data"
  and counts as unanswered. The new `Finding.decided_by` field says which fit
  decided it, and is None when no fit did. A fit that splits the pairs with
  none out of order counts only when a judge that ignores length would
  split them that cleanly with a chance of at most 1 minus the confidence
  (see Fixed). On 5 pairs where the judge picked the longer answer every
  time, 0.6.0 gave an info finding titled "The data cannot show a length
  effect in the judge's choices". It now gives the warning titled "The
  length check could not be made on this data", counted as unanswered, and
  its lead says a judge that ignores length does that "with exact
  probability p=0.2000" when option A was picked on two or three of the
  five. Four pairs never give less than p=0.3333. An info finding decided
  by the disagreement fit is now titled "The data cannot show that the
  judge departs from the humans on length", where 0.6.0 used the title
  above. When the preference fit alone shows an association, that
  finding's detail says so.
  A flagged preference fit whose direction disagrees with the share of
  longer picks says the choices are "associated with answer length" and no
  longer says the judge tends to pick the longer answer.
- **Breaking.** The length titles in `audit` say association, since neither
  fit shows that length caused a choice. "The judge is pulled by how long
  the answer is" now reads "The judge's choices are associated with longer
  answers", or "The judge's departures from the humans are associated with
  longer answers" when the disagreement fit decided it. The shorter-answer
  titles change the same way. The lead no longer says the judge ranks the
  wordier system higher "whatever it says". It now opens "The judge tends
  to pick the longer answer. A judge like that can rank the wordier system
  higher for its length alone", or the matching sentence about the pairs
  where the judge breaks with the humans.
- **Breaking.** A judge that matched the humans on every pair is no longer
  flagged for a length association that is the humans' own. On 120 pairs
  where the humans picked the longer answer more often and the judge copied
  them, 0.6.0 gave a warning titled "The judge is pulled by how long the
  answer is" whose lead said the judge can do this "while agreeing with
  humans on most pairs". It now gives a warning titled "The judge matched
  the humans on every pair, so a length association of its own could not be
  checked", opening "The judge matched the humans on all 120 pairs, so
  whatever association its choices have with length is the humans' own."
  It counts as unanswered and `decided_by` is None. A judge that broke with
  the humans on more than half the pairs gets "The judge broke with the
  humans on 120 of 120 pairs, more than half. Check that the judge's A and
  B are the humans' A and B, since a swapped order looks like this." and no
  longer reads as agreeing with them on most pairs.
- **Breaking.** `audit` reads its agreement finding against the line the
  report set, and says so when that line sits below the conventional 0.667.
  With `agreement_threshold=0.3` and an interval on alpha of 0.313 to 0.455,
  0.6.0 gave an info finding titled "Rater agreement holds up" whose detail
  printed "Nothing to do here." beside the module summary's "Fix the rubric
  before reading anything into the scores it produced." The title is now
  "Rater agreement clears the working threshold", and the detail says "This
  clears the 0.300 line this report set and not the conventional 0.667 floor
  the summary reads it against." The interval decides, and an interval that
  touches the line does not clear it. The report summary adds "Rater
  agreement passes only against the 0.300 line this report set, below the
  conventional floor of 0.667.", and the judge check does the same. The
  judge warning "The judge may come apart on a thin slice of the data" is a
  pass on that line too, and the summary names it the same way. With
  `judge_threshold=0.5`, an interval of 0.601 to 0.767 and a 20-item slice
  below it, the summary adds "The judge passes only against the 0.500 line
  this report set, below the conventional floor of 0.667." When the judge
  passes beside a named slice whose interval clears the set line and does
  not clear 0.667, the summary says so too. A warning that the data cannot
  show the line is cleared, or that sits below it, is never named that way.
- **Breaking.** A pass in the agreement and judge checks says what it
  cleared. With three raters on 80 items and an interval on alpha of 0.706
  to 0.916, 0.6.0 titled the finding "Rater agreement holds up" beside a
  module summary that says the interval runs both sides of 0.800. The title
  is now "Rater agreement clears the floor for tentative conclusions", and
  "Rater agreement holds up" is kept for an interval wholly above 0.800. The
  judge check reads "Judge-human agreement clears the floor for tentative
  conclusions" and keeps "The judge tracks the humans" for the same case.
  The pass lead "The grades reproduce at or above the 0.667 the report is
  holding them to." now reads "The interval on alpha sits wholly above the
  0.667 the report is holding the grades to.", and the judge's lead changes
  the same way, since an interval touching the line does not pass.
- **Breaking.** A slice needs 30 items before it is named. 0.6.0 named a
  slice of any size, added "That slice holds only 12 items, so treat the gap
  as provisional", and `audit` still gave the critical finding "The judge
  comes apart on one slice of the data". When only slices of fewer than 30
  items sit below the overall interval, `worst_slice` is now None and
  `slice_is_distinguishable` is False. The summary reads "Slice 'tiny'
  agrees at -0.597 on 12 items, and its interval tops out at -0.193, clear
  of the 0.896 lower bound on the overall figure. That slice holds only 12
  items, fewer than the 30 a slice needs before it is named as the worst, so
  treat the gap as provisional and grade more of them before acting."
  `audit` gives a warning titled "The judge may come apart on a thin slice
  of the data", whose action ends "This finding is provisional, since it
  rests on a slice that thin. Have humans label more items from slice 'tiny'
  before any ranking leans on it." When the overall figure already gives a
  warning, that warning stays and its detail names the thin slice. Code that
  used `worst_slice` to find a small failing slice should read `by_slice`,
  or have humans grade that slice up to 30 items.
- **Breaking.** The slice sentence in `JudgeValidation.summary()` is about
  the slice the rule picked and stays true for every mix of rows. It opens
  "Worst slice" only when no other slice has a figure as low, and "Slice"
  otherwise. It counts the slices with lower figures that were passed over
  and gives the reason for each, which is "holds fewer than 30 items", "has
  no interval" or "has an interval that reaches that bound". With one, it
  reads "Slice 'rare' has a lower figure, -0.026 on 20 items, and was passed
  over because it holds fewer than 30 items." With several, it reads "3
  slices with figures as low or lower were passed over, because each ...".
  Other slices that sit below are counted too, as "Slice 'b' sits below that
  bound too, on 60 items." "No slice carries both an agreement figure and an
  interval" is said only when that is true. When no slice can be named and
  the lowest slice has an interval of its own that reaches the overall one,
  the summary still says the two overlap, as 0.6.0 did. Otherwise it says no
  slice can be placed below the bound. With a 400-item slice the judge got
  nearly all right and a 20-item slice with no interval, 0.6.0 said "No
  slice carries both an agreement figure and an interval", though the
  400-item slice carried one. It now says "No slice can be placed below the
  0.908 lower bound on the overall figure, so the data cannot show that the
  judge does worse on any one slice. That does not mean it does equally
  well on all of them. Slice 'rare' agrees at -0.026 on 20 items and has no
  interval to place it with." Match on `worst_slice` and
  `slice_is_distinguishable`, since the text can change.
- **Breaking.** The critical slice finding in `audit` names the slice in its
  action. 0.6.0 said "Any ranking that leans on this slice is unsupported",
  after a detail that could name a different slice. It now reads "Any
  ranking that leans on slice 'hard' is unsupported", naming the slice
  `worst_slice` gives. It goes on "whatever the headline agreement says."
  only when the whole eval clears the judge threshold. Otherwise it says
  the whole eval falls short of the line, or has not been shown to clear
  it, as an entry under Fixed describes. Code that matched the old action
  needs the new one.
- **Breaking.** With `effect_of_interest` set, the power finding quotes the
  sample size for that effect. With an observed discordance rate of 0.55
  and an effect of 0.08, 0.6.0 printed "The effect at issue is 8.0 points"
  and then "To find a 5-point difference you would have needed roughly 1,725
  comparisons". It now prints "The effect at issue is 8 points, as supplied
  in the config." and "To find an 8-point difference you would have needed
  roughly 673 comparisons". With no stated effect the 5-point reference
  stays.
- **Breaking.** An effect that no number of items could find gets a warning
  titled "The effect at issue is out of reach for this design". On a paired
  design that is an effect above a discordance rate that was supplied or
  assumed, by more than float64 rounding. One system scored on 60 items,
  with no rate supplied and an effect of 0.5, got an info finding on 0.6.0
  titled "This eval was large enough for the effect at issue", although the
  assumed rate was 30%. It now gets the warning, which says "A paired
  difference cannot exceed the discordance rate, which here is 30%, so no
  number of items finds it." and asks for the rate the eval produced. On a
  smaller eval the same kind of effect was critical. One system scored on 10
  items with no rate supplied got the critical "This eval had under 80%
  power for the effect at issue" on 0.6.0 for effects of 0.31, 0.35 and 0.5.
  It now gets the out-of-reach warning, so the severity there drops from
  critical to warning. An effect of 0.29, inside the assumed rate, stays
  critical. Pass the rate your eval produced to get a verdict on the effect.
  When the eval has too few pairs for any difference to reach the power at
  any rate, as with 3 pairs at the defaults, it does not ask for the rate.
  It says "Even at a rate that allows an effect this size, this eval has too
  few pairs for any difference to reach 80% power. Restate the effect, or,
  if you expect a rate at least that large, size a larger eval with
  min_sample_size at that rate." For an effect of 1 it says to restate the
  effect below 1, since `min_sample_size` takes differences below 1. On an
  independent design it is an effect that fits neither as a rise nor as a
  drop, again up to float64 rounding. With 75% against 80% on 20 items a
  group and an effect of 0.9, 0.6.0 gave an info finding titled "The
  interval on the margin rules out the effect at issue". It now gets the
  warning, which says "On an 80% baseline a rise that large would put the
  other pass rate above 100%, and a drop that large would put it below 0%."
  and asks you to check that the effect is on the 0 to 1 scale.
- **Breaking.** When the discordance rate was measured from the scores, the
  power finding says it is an estimate and gives its exact upper bound. On
  40 paired 0/1 items with 3 discordant pairs and an effect of 0.1, the
  finding stays critical, as on 0.6.0, and now adds "The discordance rate
  was measured from these scores. It is 7.5%, 3 discordant pairs out of 40,
  and a paired difference cannot exceed it. That rate is an estimate, and
  the true rate may be higher. Its exact upper bound at 95% confidence is
  20.4%." Its action, which read "Size the next run off the figure above
  before grading anything.", now reads "No size is quoted, since no number
  of items finds an effect this size at the measured rate. A real effect
  this size would mean a true rate at least as large. Size the next run
  with min_sample_size at the rate you expect before grading anything."
- **Breaking.** On an independent design, `audit` sizes an effect as a drop
  when a rise that large would put the other pass rate above 100%. With 75%
  against 80% on 20 items a group and an effect of 0.3, the finding stays
  critical. 0.6.0 said "A 80% baseline leaves at most a 20-point difference
  before the pass rate hits 100%" and quoted no size. It now says "On an
  80% baseline a rise of 30 points would put the other pass rate above
  100%, so the effect is sized as a drop." and "To find a 30-point drop you
  would have needed roughly 78 items". When both directions fit, `audit`
  still sizes a rise. A rise within float64 rounding of the room the
  baseline leaves, such as three units in the last place above 25 points on
  a 75% baseline, counts as fitting.
- The `audit` power finding reads an effect of interest within float64
  rounding of the discordance rate as equal to it. Within rounding means at
  most four units in the last place of the larger number. It reads an
  independent effect within rounding of the largest rise or drop the
  baseline leaves room for the same way. With a supplied rate of 0.3 on 160
  items, `effect_of_interest=0.1 + 0.2` gets the finding 0.3 gets, "This
  eval was large enough for the effect at issue", as on 0.6.0. On a 60%
  baseline, `effect_of_interest=6 * 0.1` is sized as a 60-point drop, as 0.6
  is. An effect above its limit by more than rounding is still above it.
  Where the two print as one figure at one decimal place, the finding prints
  both to the place where they part.
  `effect_of_interest=float(np.float32(0.05))` beside a 5% rate reads "An
  effect of 5.0000001 points is out of reach for this design". An effect of
  0.0499 beside a supplied rate of 0.0496 reads "An effect of 4.99 points is
  out of reach for this design. A paired difference cannot exceed the
  discordance rate, which here is 4.96%". A measured rate of 62 discordant
  pairs out of 1,250 reads "It is 4.96%" beside an effect of 5 points. A
  rise of 25.045 points on a 74.96% baseline reads "On a 74.96% baseline a
  rise of 25.045 points would put the other pass rate above 100%, so the
  effect is sized as a drop." At one decimal place the figures print as
  before.
- **Breaking.** `audit` with one system and `paired=False` sizes power for a
  comparison with a second system of the same size. On 100 items, 0.6.0
  printed "This eval ran 100 items, 50 in each group" and a smallest
  difference of 24.8 points. It now prints "This eval ran 200 items, 100 in
  each group", a smallest rise of 18.2 points and a smallest drop of 19.7,
  and adds "Only one system was scored, on 100 items. The figures above are
  for comparing it with a second system scored on 100 items of its own, 200
  items in all." The severity can change, since the reach is now worked out
  on 200 items.
- **Breaking.** With `effect_of_interest` set, a margin whose interval
  clears zero and stops short of the effect gets a warning. On 300 paired
  items with an interval of 11.6% to 26.2% and an effect of 0.3, 0.6.0 gave
  an info finding titled "The margin is established, and a tighter estimate
  would take more items" that said "Nothing here weakens the result." It is
  now a warning titled "The margin is real and smaller than the effect at
  issue", and it says "Do not report the margin as large enough for the
  decision." When the interval includes the effect, the info finding adds
  "The interval on the margin includes the effect at issue, so it cannot
  tell whether the margin reaches it." When it sits wholly above, it adds
  that the margin reaches it.
- **Breaking.** The `audit` power finding no longer calls a null result
  informative while the margin's interval still contains the effect. When
  the eval could reach the effect and the margin did not settle, 0.6.0 ended
  "Nothing to do here. A null result from this eval would be worth
  something, because the eval could have found the effect if it were there."
  whatever the interval said. Beside a critical margin finding that asked
  for more items, it told the reader to do nothing. The finding stays info
  and now reads the interval. When the interval stops short of the effect in
  both directions it says "so this data rules out a difference this large. A
  smaller difference is still open, and the margin finding covers it."
  Otherwise it says which side the interval rules out, then "Power says what
  an eval this size could be expected to find before it ran. It does not
  settle what this one found, so do not read this result as showing the
  effect is absent. Run enough more items to narrow the interval, or report
  the effect as unresolved." With one system and no margin it says to read
  the margin's interval against the effect before calling a null result
  informative. On 220 paired items with 38 and 28 discordant and an effect
  of 0.11, the margin finding asks for more items or an unresolved result,
  and the power finding now gives the same advice. At an effect of 0.105 the
  shipped McNemar test has 78.7% power on that eval, so the power finding
  there is now critical, as an entry under Fixed says.
- **Breaking.** On an independent design the power figure starts from the
  reference system's measured pass rate, also when it is 0% or 100%. 0.6.0
  used a 50% baseline there and did not say so. At 0% only a rise fits and
  at 100% only a drop, and the finding says so, as in "No drop reaches 80%
  power here, since a 0% baseline leaves no room for a drop." With a passing
  all 50 items and b none, 0.6.0 printed "against a 50% baseline the
  smallest difference it could have found is 26.7 points". It now prints
  "against a 0% baseline the smallest difference it could have found is a
  rise of 14.2 points". With new passing 97 of 100 items, old all 100 and an
  effect of 0.08, 0.6.0 gave the critical "This eval had under 80% power for
  the effect at issue". It now gives the info "This eval was large enough
  for the effect at issue", with a smallest drop of 7.5 points and roughly
  186 items to find an 8-point drop. With new passing 1 of 4, old none and
  an effect of 0.6, the finding stays critical. 0.6.0 said no difference of
  any size reaches 80% power from a 50% baseline, and it now says finding a
  60-point rise would take roughly 16 items. Set against the exact power of
  the pooled test on 735 settings at each of 0% and 100%, no eval called
  large enough had exact power under 0.8. Size such an eval again from the
  figure the report now gives.
- **Breaking.** The `audit` power finding says the interval on the margin
  and the power figure are at different levels whenever `alpha` and 1 minus
  `confidence` differ by more than an ulp of `confidence` plus an ulp of
  `alpha`. The gap is worked out exactly. Decimal pairs that add to 1, such
  as 0.95 and 0.05, get no note. Neither does a level worked out as 1 minus
  the other, or a confidence of 0.9 + 0.05 beside an alpha of 0.05. With
  `confidence=0.9` the finding adds that the interval is at 90% confidence
  and the power is for a test at a 5% significance level, "so the figure
  does not say how often that interval would clear zero. Set alpha to 1
  minus confidence to line them up." An alpha of 2.2e-16 beside a confidence
  of 0.9999999999999996 gets the note, and so does a confidence two units in
  the last place above 0.95 beside an alpha one unit above 0.05. Where the
  two levels would print as figures that add to 100, the note prints both to
  the place where they part, here "95.00000000000002% confidence" and "a 5%
  significance level". 0.6.0 printed no such note.
- **Breaking.** `compare_paired` and `compare_independent` say how wide an
  interval is when its two bounds print the same, as `score_ci` does. With
  six differences that all read 0.1 but spread over a few units in the last
  place, against four scores of 0.2, `compare_independent(d, [0.2] * 4,
  method="t")` printed "Difference -0.100 (95% CI: -0.100 to -0.100,
  independent, n=10). System B is higher by this measure." It now adds "The
  interval spans 0.000000000000000083." after the bracket. An interval whose
  bounds print apart reads as before.
- **Breaking.** `rater_agreement` and `judge_validation` say when the two
  sides share no label at the nominal level. That is almost always one grade
  written two ways. With one rater writing "0" and "1" and the other "00"
  and "01" on the same 30 items, 0.6.0 read them as the same labels and
  printed "Krippendorff's alpha 1.000 (95% CI: 1.000 to 1.000, ...)". Under
  the nominal rule in Fixed it gives alpha -0.362, and the summary now adds
  "No two raters used a label in common, so no item could get two matching
  ratings. That usually means the raters wrote the same grade in different
  ways, such as '1' and '01'." Its advice reads "Check how each rater wrote
  the labels before changing the rubric or reading anything into the scores
  it produced." where it read "Fix the rubric before reading anything into
  the scores it produced." `judge_validation(["1", "0"] * 30, ["01", "00"] *
  30)` adds the matching sentences for a judge. The ordinal and interval
  levels read "01" as 1, so they print nothing new. The count is in the new
  `n_shared_labels` field. When the labels are numbers the sentence points
  at the scale. With one rater writing 4 and 5 and the other 1 and 2 on 30
  items, the summary adds "No two raters used a label in common, so no item
  could get two matching ratings. The labels are numbers, so the raters
  used different parts of the scale, such as 1 and 2 against 4 and 5. If
  the scale is ordered, level='ordinal' reads how far apart they were."
  `judge_validation` says the same for a judge and ends "Check that both
  sides used the same scale before reading this as disagreement over the
  rubric." The new `text_labels` field says which wording applies.
- **Breaking.** When no two raters share a label, the `audit` rater finding
  gives one piece of advice. With one rater writing "1" and "2" and the
  other "01" and "02" on 40 items, 0.6.0 read them as the same labels and
  the finding was "Rater agreement holds up". It is now the warning "Rater
  agreement is below the working threshold". The module summary inside it
  says to check how each rater wrote the labels, and the action reads "Check
  the labels first. Write each grade the same way for every rater and run
  this again. Until then the item table cannot tell an unclear rubric from
  one grade written two ways." When the labels are numbers the action reads
  "Check the labels first. Ask each rater what the numbers they used stand
  for, settle one meaning for each in the rubric, and grade the items
  again." Raters who share a label keep the rubric advice.
- **Breaking.** With two raters, `rater_agreement` says why there is no
  leave-one-out alpha. Dropping one of two leaves a single rater, so each
  one is undefined. 0.6.0 ended such a summary with "Every leave-one-out
  alpha is undefined, so the data cannot show that any one rater is pulling
  alpha down." It now ends with "Leaving one rater out needs at least three
  raters, since dropping one of two leaves nobody to compare." With three or
  more raters the old sentence stays.
- **Breaking.** A leave-one-out alpha equal to alpha prints as no change.
  With a fourth rater who graded only items nobody else graded, 0.6.0
  printed "0.601 without r4 (+0.000)" and this release prints "0.601 without
  r4 (no change)". A shift within 8 units in the last place of the larger of
  1 and the two alphas counts as no change, since the arithmetic alone can
  move alpha that far. Without that rule the new figure formatting would
  print such a shift as rounding digits, such as "+0.00000000000000022".
  `rater_dropout` keeps every figure as computed.
- **Breaking.** `rater_agreement` and `judge_validation` no longer read an
  interval with no width as clearing a line. On 40 items that two raters
  graded the same, half of them 1, 0.6.0 printed "Krippendorff's alpha 1.000
  (95% CI: 1.000 to 1.000, nominal, 40 of 40 items graded more than once).
  The whole interval sits above 0.800, the conventional bar for treating
  coded data as reliable." The text after the bracket now reads "Every
  resample gave alpha 1.000, so the interval has no width and does not
  measure sampling error. A perfect record on 40 items graded more than once
  is still consistent with some disagreement on items like these. The point
  estimate sits above 0.800, the conventional bar for treating coded data as
  reliable. This interval cannot show how far below 1.000 agreement could
  fall on more items." `judge_validation` on the same labels changes the
  same way, with "A perfect record on 40 items". When too many resamples
  come back undefined, the sentence that opened "No interval:" now opens
  "There is no interval." and goes on as before. On six items that both
  raters graded 1 apart from one 0 from the first, `rater_agreement` with
  `seed=0` printed "No interval: 307 of 1000 resamples came back undefined"
  and now prints "There is no interval. 307 of 1000 resamples came back
  undefined". `bradley_terry` and `to_elo` change the same way. On a board
  of three models where a lost 2 of its 40 comparisons, both printed "No
  interval: 122 of 1000 resamples came back undefined" and now print "There
  is no interval. 122 of 1000 ...". Code that matched these sentences should
  read the fields. An interval with no width has `ci_low` equal to
  `ci_high`, and a missing one has NaN bounds.
- **Breaking.** `length_bias` summaries state each fit as a plain sentence.
  "Judge preference against length: 333 characters of extra length
  multiplies the odds ..." now reads "In the judge preference model, 333
  characters of extra length multiplies the odds ...". "Judge-human
  disagreement against the same length difference, oriented by what the
  humans picked: 326 characters multiplies the odds ..." now reads "In the
  disagreement model, judge-human disagreement is fitted against the same
  length difference, oriented by what the humans picked, and 326 characters
  multiplies the odds ...". This entry changes the wording only. The
  intervals and p-values change for the reason given in the entry on the
  profile likelihood interval.
- **Breaking.** `length_bias` reports the profile likelihood interval and
  the likelihood ratio p-value for each slope. 0.6.0 reported Wald figures,
  which lose power as an association gets stronger (Hauck and Donner, 1977).
  Take 40 pairs with gaps of 10 to 200 characters either way, where the
  judge picked the longer answer on all but the pair with a gap of 20. 0.6.0
  printed "Judge preference against length: 121 characters of extra length
  multiplies the odds the judge picks that answer by 1420913.75 (95% CI:
  0.02 to 86194005100071.88, p=0.1213, 40 pairs)" and said the data could
  not show that length moved the judge. It now prints "In the judge
  preference model, 121 characters of extra length multiplies the odds the
  judge picks that answer by over 1000000 (95% CI: 93.66 to over 1000000,
  p<0.0001, 40 pairs)." In `audit` the info finding titled "The data cannot
  show a length effect in the judge's choices" is now a warning titled "The
  judge's choices are associated with longer answers". The interval leaves
  out zero exactly when the p-value is below 1 minus the confidence, at
  every level. Both bounds are finite whenever the outcomes overlap. Slopes
  are unchanged. `ci_low`, `ci_high`, `p_value` and their disagreement
  counterparts hold the new figures, so intervals and p-values on any fitted
  data move. Take a judge that picked the longer answer on 70 of 100 pairs,
  over gaps of 1 to 10,000 characters. Its interval went from 0.92 to 2.29
  (p=0.1072) to 0.95 to 2.43 (p=0.0837). An odds ratio above a million now
  prints as "over 1000000", and one below a millionth as "under 0.000001".
  The fields keep the full value. The new test runs liberal on few pairs. A
  judge that ignores length was flagged on 9.1% of datasets at 10 pairs and
  6.9% at 20, where 5% is the target, as described under Documented. The
  `length_bias` docstring gives these figures. For the Wald figures, fit the
  model with `statsmodels`.
- **Breaking.** When a `length_bias` fit cannot show an association, the
  summary says what the fit can miss. After "That does not mean length plays
  no part in its choices." it adds "The model reads the size of the gap, so
  it can miss a judge that favours the longer answer as often at a small gap
  as at a large one. The share of longer picks above is the figure to read
  for that." The `audit` length finding carries the same sentences. In
  `examples/length_bias_study.py`, take a judge that picked the longer
  answer on 75% of 100 pairs at any gap. The fit missed it on 44.4% of
  datasets when the gaps were log-normal with a log SD of 2, and a sign test
  on the share missed it on 0.1%. Read the share of longer picks that the
  summary gives beside the fit.
- **Breaking.** `bradley_terry` says beside its separable count that each
  pair is read on its own. On the README's six-model board the summary adds
  "Each pair's interval is read on its own, so across 15 pairs some
  separations can come from chance." after "7 of 15 pairs are separable at
  95%, meaning the interval on the gap between the two ratings excludes
  zero." The sentence is left out when no pair separates or there is only
  one pair. Documented gives the measured rate.
- **Breaking.** `bradley_terry` gives no interval when too few items carry a
  decisive result. An item carries one when some model won more of its
  comparisons there than it lost, so an item of ties alone does not count. A
  95% interval needs 6 such items, a 90% interval 5 and a 99% interval 8,
  the rule `compare_paired` has for items that differ. Two models with 4
  wins, 0 losses and 6 ties on 10 items printed "1 of 1 pair is separable at
  95%, meaning the interval on the gap between the two ratings excludes
  zero. Every pair is ordered by this data." with a gap interval of 0.20 to
  1.73. The ratings now come back with NaN bounds and no pair is separable.
  The summary says "There is no interval. 4 of the 10 items carry a decisive
  result, and a 95% interval needs at least 6." and gives the reason. With
  `resample="comparisons"` the rule counts comparisons. The counts are in
  the new `BTResult` fields `n_resampled`, `n_decisive` and
  `n_decisive_needed`. Compare the models on more items. Above the minimum
  the intervals still run narrow when items are few. With four equally
  strong models, every pair judged once on every item, 10.5% of pairs
  separated at 6 items, 7.8% at 12 and 6.0% at 40, where 5% is the target.
  The `bradley_terry` docstring has the full table and
  `examples/pairwise_few_items_study.py` reproduces it.
- **Breaking.** `BTResult.summary()` says how many items the intervals
  resample. On the README's six-model board it adds "The intervals resample
  the 600 items, so 600 is the sample size behind them." before "Ratings are
  anchored on m1 at 0." Under `resample="comparisons"` the sentence counts
  comparisons, as in "The intervals resample the 30 comparisons one at a
  time, so 30 is the sample size behind them." Where those comparisons share
  items, the warning that such intervals can run narrow is printed in its
  place, as before.
- **Breaking.** `compare_paired` and `compare_independent` end their summary
  with a sentence when the interval and the method's own test disagree
  about zero. On 200 paired 0/1 items where one system won 39 and the other
  23, 0.6.0 printed "Difference 8.0% (95% CI: 0.3% to 15.7%, paired,
  n=200). System A is higher by this measure. 62 of 200 items changed
  between systems." The summary now adds "McNemar's test gives p=0.0568,
  which does not reject a difference of zero at the 5% level. The test and
  the interval disagree about zero, so read the direction as borderline
  until more items settle it." The signed-rank test, the bootstrap test on
  the same resamples and Welch's t test get the same sentence under their
  own names. The score interval in `compare_independent` never parts from
  its pooled z test, and its sentence names Fisher's exact test, as a later
  entry describes. A test with no p-value
  beside an interval that excludes zero reads "gave no p-value, so nothing
  backs the interval about zero." `audit` findings that quote the summary
  carry the sentence too. Since it holds an apostrophe, `repr` of such a
  summary uses double quotes. A test rejects only when its p-value is below
  1 - confidence, and the level is worked out in decimal, so a p-value of
  exactly 0.05 does not reject at 95%. A bootstrap p-value lands there
  whenever 2.5% of the resamples sit on the far side of zero. On one set of
  15 paired items with `seed=4844`, 0.6.0 printed "Difference 0.785 (95%
  CI: 0.002 to 1.597, paired, n=15). System A is higher by this measure."
  beside a bootstrap p-value of 0.05, and `audit` gave an info finding
  titled "The headline margin clears zero". The summary now adds "The
  bootstrap test on the same resamples gives p=0.0500, which does not
  reject a difference of zero at the 5% level." and the rest of the
  sentence. `audit` with `claims_direction=True` gives the margin the
  critical finding "The headline margin is borderline", since it reads the
  margin by the same rule as the summary.
- **Breaking.** `compare_independent` checks a winner its score interval
  names against Fisher's exact test on the same two groups. The score
  interval and the pooled z test in `p_value` are large-sample methods, and
  on small groups the interval clears zero more often than its level
  allows. With no true difference, at the worst common pass rate, the 95%
  interval cleared zero on up to 12.5% of samples with groups of 2 and 2,
  7.0% with 4 and 4, 7.7% with 8 and 8, 10.7% with 1 and 30, 10.0% with 2
  and 50 and 5.7% with 50 and 50. When the interval clears zero and
  Fisher's test does not reject, the summary calls the direction
  borderline. On 0.6.0 `compare_independent([1, 1], [0, 0])` printed
  "Difference 100.0% (95% CI: 2.0% to 100.0%, independent, n=4). System A
  is higher by this measure." It now adds "The score interval is a
  large-sample method. Fisher's exact test gives p=0.3333, which does not
  reject a difference of zero at the 5% level. The test and the interval
  disagree about zero, so read the direction as borderline until more items
  settle it." Three passes of four against none of four get the same
  sentence with p=0.1429. With no true difference, a winner named with no
  such sentence now comes up on 0% of samples with groups of 2 and 2, 0.8%
  with 4 and 4, 2.1% with 8 and 8, 1.2% with 1 and 30, 2.4% with 2 and 50
  and 3.5% with 50 and 50, and never on more than 5%. At 95% the smallest
  groups that can give one are 3 and 4, 2 and 5, and 1 and 20. The
  estimate, the interval and `p_value` are unchanged. Fisher's test is
  conservative, so some real differences read as borderline too. With 50
  items in each group at pass rates of 50% and 75%, the interval clears
  zero on 74.5% of samples and a winner is named with no borderline
  sentence on 67.5%. Ten passes of ten against none of ten still print
  "System A is higher by this measure." with nothing added. Text that
  matched the old ending needs the new sentence. Read the new
  `exact_p_value` beside `p_value`, or score more items.
- **Breaking.** `audit` reads a score margin that Fisher's exact test does
  not back as borderline. On 0.6.0 `audit(scores={"new": [1, 1], "old":
  [0, 0]}, config=AuditConfig(paired=False))` opened "No critical findings.
  1 warning and 3 for context." and gave an info finding titled "The
  headline margin clears zero". It now opens "1 critical finding, 1 warning
  and 2 for context." and the margin finding is critical and titled "The
  headline margin is borderline". Its lead reads "Its interval is the score
  interval and its test is Fisher's exact test, two procedures that can
  disagree near zero." With a claimed winner the finding takes the
  borderline titles the paired margins use, such as "The headline margin is
  borderline and points toward the claimed winner". Score more items before
  reporting a direction from such a margin.
- **Breaking.** The signed-rank summary in `compare_paired` names its
  estimate and says what `n` counts. On 0.6.0 `compare_paired([1, 2, 3, 4,
  5, 6, 7, 8, 5, 5], [2, 4, 1, 7, 9, 3, 12, 2, 5, 5], method="wilcoxon")`
  printed "Difference -0.750 (95% CI: -3.500 to 2.500, paired, n=8)." It
  now prints "Hodges-Lehmann shift -0.750 (95% CI: -3.500 to 2.500, paired,
  n=8 items that differ)." The shift is the median of the pairwise averages
  of the per-item differences, and it can sit far from the mean
  difference, which is -0.4 here. Items the two systems tie on carry no
  sign and are set aside, so `n` counts the 8 items that differ out of 10.
  The numbers are unchanged. One item reads "n=1 item that differs". The
  other methods still print "Difference" and "n=". Text that matched the
  old head of a signed-rank summary needs the new one.
- **Breaking.** The `audit` summary opens "Not every check could give an
  answer." whenever a check had data it could not use. Power on continuous
  scores, and compare and power with three or more systems, now count as
  such checks. On two continuous systems of 40 items with `seed=0`, 0.6.0
  printed "No critical findings and no warnings. The 2 checks that ran did
  not find a problem in what they could test. That does not mean the eval
  is sound. 5 checks could not run for lack of data. They are listed at the
  end." It now prints "Not every check could give an answer. The 2 checks
  that ran did not find a problem in what they could test. That does not
  mean the eval is sound. The pairing of the two systems was inferred from
  equal length, and the margin finding says how to confirm or override it.
  4 checks could not run for lack of data and 1 check had data it could not
  use. They are listed at the end." With `paired=True` the pairing sentence
  goes and the rest stays. On three 0/1 systems of 50 items, the summary
  opened "No critical findings and no warnings." and ended "6 checks could
  not run for lack of data." It now opens "Not every check could give an
  answer." and ends "4 checks could not run for lack of data and 2 checks
  had data they could not use." Two 0/1 systems of different lengths keep
  their opener and get the same split in the count. Read `had_data` on each
  entry of `report.not_run` to tell the two kinds apart.
- **Breaking.** An agreement or judge warning whose interval sits wholly
  below 0.667 changes the report summary. 0.6.0 said "The checks that ran
  did not find a problem that leaves the conclusion unsupported. That does
  not mean the eval is sound." It now says, for example, "Rater agreement
  sits wholly below the conventional floor of 0.667, so the scores from
  these raters do not support firm conclusions." The sentence also stands
  beside a borderline margin and beside a claim whose direction was not
  checked. There it comes right after the finding counts. With raters at
  alpha 0.201 (95% CI: 0.007 to 0.394) beside a margin whose direction was
  not checked, the summary reads "No critical findings. 3 warnings and 2
  for context. Rater agreement sits wholly below the conventional floor of
  0.667, so the scores from these raters do not support firm conclusions.
  The claimed direction was not checked, so this report cannot say whether
  the margin supports the claim." An estimate with no
  interval never reads that way, whether `n_boot=0` asked for none or too
  many resamples were undefined for one, since it could sit either side of
  the floor. The sentence needs a finite interval below 0.667, or items
  that all carry the same labels, so that no resample can move the value.
  On 30 items where the second rater gives the other label on every fifth,
  with `n_boot=0`, alpha is about 0.6. 0.6.0 gave the summary above. It now
  says "No check that ran gave an answer, so this report has not tested the
  conclusion. 1 check had data and could not give an answer. Its finding
  says why."
- **Breaking.** A report in which no check that ran gave an answer no longer
  says the checks found no problem. On those 30 items with `n_boot=0` the
  only finding is an unanswered rater warning. 0.6.0 said "The checks that
  ran did not find a problem that leaves the conclusion unsupported. That
  does not mean the eval is sound. Report the result with what the warning
  says attached." It now says "No check that ran gave an answer, so this
  report has not tested the conclusion." One answered check brings back the
  usual reading, and a critical finding keeps the critical verdict.
- **Breaking.** An agreement check with no item graded twice counts as a
  check that had data and could not give an answer. The finding "Agreement
  was never measurable" stays critical, its `answered` is False, and
  `AuditReport.unanswered` holds "agreement". With 20 ratings on 20
  different items, the summary now adds "1 check had data and could not give
  an answer. Its finding says why." before the count of checks that could
  not run.
- **Breaking.** `position_bias` says when it has too few decisive
  judgements to test position. n of n can reject a half only from 6
  judgements at 95%, 5 at 90% and 8 at 99%, or as many flips when each pair
  ran in both orders. With position A winning 5 of 5, 0.6.0 said "The
  interval includes 50%, so the data cannot show that position moved the
  judge." It now says "At 5 judgements no outcome can clear 50% at 95%. If
  every one went to one position, the exact binomial test would give
  p=0.0625, and it needs at least 6 decisive judgements to reject a half.
  So this check could not test position." The new `status` field is
  "too_few_to_test" in that case, and `has_position_effect` is False. In
  `audit` the same data gave an info finding titled "The data cannot show a
  position effect in the pairwise judgements" and a summary that opened "No
  critical findings and no warnings." It now gives a warning titled "The
  position check could not be made on this data", counted as unanswered,
  and the summary says "1 check had data and could not give an answer."
  Judge at least 6 pairs that are not ties.
- **Breaking.** In a study that ran each pair in both orders, `audit` warns
  when the order sets the judge's verdict on most pairs. With the judge
  naming the same answer both times on 10 of 40 pairs, and the flips split
  evenly between the two positions, 0.6.0 gave an info finding titled "The
  data cannot show a position effect in the pairwise judgements" and a
  summary that opened "No critical findings and no warnings." It now gives
  a warning titled "The judge's verdict changes with the order on most
  pairs". Its lead gives the exact 95% Clopper-Pearson upper bound on the
  share called the same way, 41.2%, below a half. The info finding for a
  study that judged each pair once now says that design "cannot see a
  judge whose verdict on a pair would change with the order".
- **Breaking.** In a study that ran each pair in both orders, `audit` reads
  which way the flips lean on the flips alone, as `position_bias` does.
  With 1 to 5 flips at 95%, no outcome could show a lean, however many
  pairs ran. With 35 of 40 pairs called the same way and all 5 flips going
  to the answer shown first, 0.6.0 gave an info finding titled "The data
  cannot show a position effect in the pairwise judgements". It now gives
  a warning titled "The position check could not test the direction of
  the flips", counted as unanswered. Its lead says "Which way those flips
  lean is the test of position bias, and 5 flips are too few for any
  outcome to show a lean at 95% confidence." The same holds at 6 and at 10
  pairs with 5 flips. A study with no flips at all keeps the info finding.
- **Breaking.** The agreement, judge, Bradley-Terry, score and comparison
  summaries say when there are too few resamples for the interval. Below
  2 / (1 - confidence) rounded up, which is 40 at 95%, 20 at 90% and 200
  at 99%, `rater_agreement`, `cohens_kappa`, `fleiss_kappa`,
  `judge_validation`, `bradley_terry` and `to_elo` add, for example, "10
  resamples leave fewer than one in each tail of a 95% interval, so the
  bounds sit at or near the most extreme resamples drawn and do not
  estimate a 95% interval. Use at least 40 resamples, and 1000 or more for
  anything you report." `score_ci`, `compare_paired` and
  `compare_independent` add the same sentence after the interval when the
  bootstrap ran. `score_ci(scores, n_boot=1, seed=0)` on ten scores printed
  "Mean score 0.576 (95% CI: 0.585-0.585, n=10). The interval spans 0.000."
  and now prints "Mean score 0.576 (95% CI: 0.585 to 0.585, n=10). 1
  resample leaves fewer than one in each tail of a 95% interval, ..."
  before "The interval spans 0.000." These functions still accept such
  counts. `audit` refuses them, as described under Fixed.
- **Breaking.** The summary of a bootstrap interval from `score_ci` on fewer
  than 20 scores says that the interval runs narrow. `score_ci([3.1, 3.9])`
  now ends "With only 2 observations this estimate is weak regardless of the
  point value. A bootstrap interval on fewer than 20 scores tends to run too
  narrow, so it misses the true mean more often than its 95% level says."
  The numbers are unchanged. In `examples/small_sample_bootstrap_study.py`,
  4,000 samples per size, the 95% interval held the true mean of normal
  scores on 49.2% of samples at 2 scores, 75.5% at 3, 85.4% at 6, 89.4% at
  10, 92.1% at 20 and 93.5% at 50. On exponential scores it was 46.2%,
  70.3%, 81.5%, 85.9%, 89.8% and 93.0%. The `score_ci` docstring gives every
  size. Text that matches the old ending needs the new sentence.
- **Breaking.** The paired out-of-reach sentence in the `PowerResult`
  summary holds at the rate it was given, since that rate may be a
  measurement whose true value is higher. `detectable_effect(40,
  discordance_rate=0.075)` printed "A difference can never exceed the
  discordance rate, which here is 7.5%, so no difference of any size
  reaches 80% power here." It now prints "A difference can never exceed
  the discordance rate, so at a rate of 7.5% no difference of any size
  reaches 80% power." The sentence before it, "Reaching 80% power here
  would take a difference of 11.8 points.", is unchanged. `audit` carries
  this summary in its power finding. When no rate was supplied, the
  out-of-reach summary now says the 30% was assumed, as the summary of a
  difference in reach always has. On 0.6.0 `detectable_effect(10)` said
  "which here is 30%" and never said where the 30% came from. It now adds
  "The discordance rate was not supplied, so 30% was assumed. That is a
  conservative stand-in and it is not a measurement." after the sentence
  on discordant pairs. Out of reach, a lower rate keeps the eval out of
  reach, since the difference needed grows with the square root of the
  rate while its cap is the rate itself. So the next sentence there is "A
  lower rate would leave this eval out of reach too, and only a higher one
  could bring a difference in reach. Supply the rate your own eval
  produced." `detectable_effect(23)` is out of reach at the
  assumed 30% and at every lower rate, and in reach at 50%. When no
  difference of any size reaches the power at that many pairs, as at 2 or
  3 pairs at the defaults, the number of pairs is the cause and the rate
  plays no part. The summary says so in place of the sentence on the cap.
  `detectable_effect(2, discordance_rate=0.5)` printed "A difference can
  never exceed the discordance rate, which here is 50%, so no difference
  of any size reaches 80% power here." after "No difference reaches 80%
  power at this size." It now prints "That holds at every discordance
  rate, since 2 pairs are too few for any difference to reach it." there.
  With the rate assumed, the summary adds the sentences on the assumed 30%
  and nothing on what a lower or higher rate would do.
- **Breaking.** The power summary no longer calls the assumed 30% "a
  conservative stand-in" where the difference it sizes is at or above 30%,
  or where it gives the shipped test's power at a difference equal to the
  rate. A real difference of 30 points or more needs a rate at least that
  large. Beside the shipped test's figure, a lower true rate leaves fewer
  discordant pairs. There the summary says "The discordance rate was not
  supplied, so 30% was assumed. It is not a measurement." The `audit` power
  finding does not call it conservative either where it gives the shipped
  test's power at the effect at a rate of exactly 30%, since a lower true
  rate can give that test less power. One system scored on 13 items with
  `paired=True`, `alpha=0.25`, `power=0.8` and `effect_of_interest=0.291`
  got the info finding "This eval was large enough for the effect at issue"
  on 0.6.0, which called 30% a conservative stand-in. It is now critical and
  gives the shipped test 55.2% power at a rate of exactly 30%. At a rate of
  29.1% the test has 55.1%. Such a finding says once that the rate is not a
  measurement. On 0.6.0 `min_sample_size(0.3)` called 30% "a conservative
  stand-in" and ended "Supply the rate your own eval produced, since a lower
  rate needs fewer pairs and a higher one needs more." It now says "It is
  not a measurement." and ends "Supply the rate your own eval produced,
  since the figures here depend on it." It ends that way too where the
  lowest rate the difference allows needs no fewer pairs than the size
  quoted, or a rate of 100% needs no more. That covers a size at the fewest
  pairs `min_sample_size` returns at that level, 6 at a 5% level, since no
  rate gives fewer. `min_sample_size(0.29, power=0.1)` needs 6 pairs at
  every rate from 29% to 40%, and its summary no longer says a lower rate
  needs fewer. `min_sample_size(0.299)` needs 24 pairs at every rate from
  29.9% to 30%, and on 0.6.0 its summary said a lower rate needs fewer too.
  It now ends as above. The same holds for `min_sample_size(0.296)` and
  `min_sample_size(0.293)`, 25 pairs each, and `min_sample_size(0.291,
  power=0.6)`, 17 pairs. `audit` carries the summary, so the power finding
  for one system on 16 items with `paired=True`, `power=0.6` and
  `effect_of_interest=0.291` changes the same way.
- **Breaking.** A claim that ends in a full stop, a question mark or an
  exclamation mark no longer gets a second full stop in the `audit`
  summary. "Claim under audit: Model A beats model B.." now reads "Claim
  under audit: Model A beats model B."

### Added

- `InsufficientDataError`, exported from `evalaudit`. It is raised when the
  data are valid but too few or too uniform for the statistic asked for. It
  subclasses `ValueError`, so code that catches `ValueError` keeps working.
  `audit` catches this one class and reports the check as unanswered.
- `ScoreCI.n_boot` and `ComparisonResult.n_boot`, the number of resamples
  behind a bootstrap interval, and None for methods that do not resample.
  Each defaults to None. `ScoreCI.n_boot` is the last field and
  `ComparisonResult.n_boot` comes just before `exact_p_value`, so a result
  built by position the 0.6.0 way still works.
- `ComparisonResult.exact_p_value`, Fisher's exact test on the two groups,
  two-sided, for the score method on independent 0/1 scores, and None for
  every other method. It comes after `n_boot` and defaults to None, so a
  result built by position the 0.6.0 way still works and reads as before.
- `AuditConfig.judge_level`, the level at which the judge check reads the
  human and judge labels. None, the default, means the same as `level`.
  With `level="ordinal"` for 1 to 5 rubric grades and
  `judge_level="nominal"` for pass and fail labels, each check reads its
  own labels correctly. At a non-nominal judge level, labels must be
  numbers or text that reads as a number, such as "3", as in
  `judge_validation`. Words are refused with a message that names the judge
  labels, as described under Fixed.
- A `confidence` argument on `position_bias` and `length_bias`, last and
  defaulting to 0.95. `position_bias(..., confidence=0.9)` raised
  "TypeError: position_bias() got an unexpected keyword argument
  'confidence'" and now prints "90% CI". `audit` passes its own
  `confidence` to both.
- New fields, each appended with a default so 0.6.0 construction still
  works. `KappaResult` gains `ci_low`, `ci_high`, `confidence`, `n_boot`,
  `n_boot_usable`, `resampled`, `n_dropped`, `n_ratings_per_item` and a
  `has_interval` property. `AgreementResult` and `JudgeValidation` gain
  `identical_items`. `LengthBias` gains `status`, `separation_direction`,
  `disagreement_status` and `disagreement_separation_direction`, with
  `separated` and `disagreement_separated` properties. `BTResult` gains
  `converged`, `n_boot_unconverged`, `n_missing_winners`,
  `undefeated_groups` and `winless_groups`. `Finding` gains `answered`,
  `decided_by` and `lower_bound`. `lower_bound` is the lower bound on
  alpha an agreement or judge finding read at the nominal level for items
  with no disagreement, and None elsewhere. `SkippedCheck` gains
  `had_data`. `AuditReport` gains
  `pairing_inferred` and an `unanswered` property. `ScoreCI` and
  `ComparisonResult` gain a `has_interval` property. `PowerResult` gains
  `direction`, `rise`, `drop` and `shipped_power`, all None by default.
  `direction` is "rise", "drop", "either" at a baseline of exactly 0.5, or
  None. `rise` and `drop` hold the smallest rise and drop that reach the
  power on an independent design, and NaN for a direction that none reaches.
  `shipped_power` is the power of the shipped McNemar test at the effect at
  issue. The `audit` power finding sets it on the result it carries where it
  prints that power for an eval that falls short or a rate that was assumed,
  and the summary then does not call an assumed 30% conservative.
  `AgreementResult` and `JudgeValidation` gain `text_labels`. `PositionBias`
  gains `status`, one of "tested", "too_few_to_test", "nothing_scored" or
  "no_flips", worked out from the counts for a result built by hand.
  `LengthBias` gains `separation_p_value` and
  `disagreement_separation_p_value`, NaN by default. `PositionBias` gains
  `n_repeats`, 0 by default, the count of repeat judgements left out.
  `BTResult` gains `n_resampled`, `n_decisive` and `n_decisive_needed`,
  None by default. They give the units the intervals resample, how many of
  them carry a decisive result, and how many an interval needs.
- `AuditConfig.claimed_winner`, an optional name for the score system the
  claim says is better. Higher scores are read as better. For a metric where
  lower is better, pass 1 minus each 0/1 score, or the negated score for a
  continuous metric. It identifies the direction the claim asserts
  independently of the order the score systems were supplied in. The margin
  finding then takes one of four states. When the interval puts the claimed
  winner ahead, the finding is info, titled "The headline margin supports
  the claimed winner", and the summary adds "The interval on the margin puts
  new ahead, as the claim says." When the margin's interval excludes zero
  against the claimed winner, the margin finding is critical, titled "The
  headline margin contradicts the claimed winner". With
  `claimed_winner="new"`, new scoring 20% and old 80%, the critical verdict
  in the report summary ends with "The interval on the margin shows new
  behind, against the claim." in place of "That does not mean the
  conclusion is wrong." With `effect_of_interest` set, the power finding
  beside it is titled "Power has no bearing on a margin that contradicts
  the claimed winner" and no longer says "Nothing here weakens the
  result". When the interval includes zero,
  or the margin is borderline, the claim is neither supported nor
  contradicted. A losing point estimate whose interval includes zero
  produces "The headline margin does not exclude zero". That finding does
  not claim the opposite winner has been established. When the margin has
  no interval at all, the finding is titled "The headline margin cannot be
  tested on this data", and the summary adds "The claim that new is better
  cannot be checked on this data." With any critical finding other than a
  contradicted margin, the verdict keeps "That does not mean the conclusion
  is wrong." `claimed_winner` requires exactly two systems and
  `claims_direction=True`, and a refusal names what was passed. It is
  matched against the system names as a string, so `claimed_winner=1` names
  the system passed under the key `1`. The field is appended, preserving
  existing positional construction of `AuditConfig`.
- `AgreementResult` and `JudgeValidation` gain `n_shared_labels`, appended
  with a default of None. It counts the distinct labels that two or more
  raters used on the items graded more than once, or that both the judge
  and the humans used, compared the way alpha compares them. A result built
  by hand keeps None and reads as before.
- `bootstrap_test_references` in `examples/coverage_validation_study.py`
  runs the two 40,000-dataset references that centre the bootstrap
  coverage tests for `score_ci` and `compare_paired`. Run it with `python
  examples/coverage_validation_study.py references`. It reproduced the
  37,739 and 37,723 covered datasets the tests cite, in 108 seconds.

### Fixed

- **Breaking.** On 0.6.0, `audit` asked only whether the margin's interval
  excluded zero, so a margin against the claim could produce "No critical
  findings and no warnings." Any `claim` text with `claims_direction=True`
  and no `claimed_winner` now gets a comparison warning when the interval
  excludes zero, titled "The claimed direction was not checked". The text is
  displayed and never parsed, so the warning fires whatever the text says.
  A claim of nothing but spaces is no claim and gets no warning. Set
  `claimed_winner` to the system the claim names. Generic comparisons
  without claim text keep their existing behaviour. The report summary also
  states that it cannot say whether the margin supports a claim whose
  direction was not checked. With other warnings in the report, it then says
  "Once the direction is checked, report the result with what the other
  warning says attached.", or "what the other warnings say attached" for
  more than one. With a critical finding from another check, the summary
  keeps the critical verdict and adds "The claimed direction was not checked
  either. Set claimed_winner to the system the claim says is better."
  Human-baseline support in `audit` is unchanged. Pairing is still inferred
  from equal length, and the report now says so, as described under
  Changed.
- **Breaking.** A bootstrap needs at least 2 observations and at least 2
  distinct values. Below that every resample is the same data, and 0.6.0
  returned an interval of width zero that read as a firm result.
  `score_ci([0.4] * 5)` printed "Mean score 0.400 (95% CI: 0.400-0.400,
  n=5)". `compare_paired([0.9], [0.1], method="bootstrap")` printed
  "Difference 0.800 (95% CI: 0.800 to 0.800, paired, n=1). System A is
  higher by this measure." Two constant groups in `compare_independent`
  gave -0.200 to -0.200 and "System B is higher". Each now raises
  `InsufficientDataError` with the reason and what to do, such as using
  `method="wilson"`, `"mcnemar"` or `"score"` for 0/1 data, or scoring more
  items. A group of one in `compare_independent` is refused too, since its
  interval carried only the other group's spread. One constant group beside
  a varying one still computes. Values that differ only by floating-point
  rounding, within 4 units in the last place of the largest value, count as
  equal. Scores given as float32 or float16 are read as stored and carry the
  storage bound a later entry describes. Paired differences that all read
  0.1 after rounding printed "Difference 0.100 (95% CI: 0.100 to 0.100,
  paired, n=6)" and now raise, saying they "differ only by floating-point
  rounding". The same rule applies to the `auto` method wherever it picks
  the bootstrap. Catch `InsufficientDataError` or `ValueError` around these
  calls, or check the data first.
- **Breaking.** The bootstrap and signed-rank intervals in `compare_paired`
  need a minimum number of items on which the two systems differ. It is 5
  at 90% confidence, 6 at 95%, 7 at 97.5% and 8 at 99%. With fewer, a test
  that flips the sign of each difference cannot reach a p-value below 1
  minus the confidence, which is what the summary takes as rejecting, and
  0.6.0 gave an interval that could clear zero anyway. A smallest p-value
  equal to 1 minus the confidence counts as too few, so 3 items at 75% and
  4 at 87.5% are refused. `compare_paired([0.9, 0.8, 0.7], [0.1, 0.2, 0.3],
  method="wilcoxon")` printed "Difference 0.600 (95% CI: 0.400 to 0.800,
  paired, n=3). System A is higher by this measure." beside p=0.25. Two
  items under the bootstrap printed "Difference 0.450 (95% CI: 0.300 to
  0.600, paired, n=2). System A is higher by this measure." Both now raise
  `InsufficientDataError`, as in "a and b must differ on at least 6 items
  for a bootstrap interval at 95%, got 2. Items on which the two tie carry
  no sign." The message gives the p-value floor beside what rejecting
  takes and says to score more items. Items that tie, up to rounding, do
  not count. `auto` on continuous
  scores is affected the same way. On 0/1 scores `auto` uses McNemar's test
  and Tango's interval, which are unchanged, and the message for 0/1 data
  points to `method="mcnemar"`. `audit` reports such a margin as "The
  headline margin cannot be tested on this data".
- **Breaking.** The bootstrap in `compare_independent` needs groups large
  enough for a permutation test of the difference to reach the level. That
  is, 2 divided by the number of ways to split the items into the two
  groups must be below 1 minus the confidence. At 95% the smallest
  accepted sizes are 4 and 4, 3 and 5, and 2 and 8. At 90% groups of 3 and
  3 give 2 / 20, exactly 0.1, so they are refused, and 3 and 4 are
  accepted. On groups of 3 and 3,
  0.6.0 printed "Difference 0.550 (95% CI: 0.483 to 0.617, independent,
  n=6). System A is higher by this measure." It now raises
  `InsufficientDataError`, "a and b must hold enough items for a bootstrap
  interval at 95% to be able to exclude zero, got 3 and 3.", and names
  sizes that would do, "such as 4 in each group, or 5 beside a group of 3".
  The message names only the level asked for. `auto` on continuous scores
  is affected the same way. `method="t"` and `method="score"` are
  unchanged.
- **Breaking.** The signed-rank test and interval in `compare_paired` read
  differences within 4 units in the last place of the largest score as ties,
  and give differences within rounding of each other one rank. Scores given
  as float32 or float16 are read as stored and carry the storage bound a
  later entry describes. On 20 items where 12 pairs set 0.1 + 0.2 against
  0.3, 0.6.0 counted those 12 as differences and printed "Difference 0.000
  (95% CI: 0.000 to 0.500, paired, n=20). System A is higher by this
  measure." with p=0.0282. It now prints "Hodges-Lehmann shift 0.250 (95%
  CI: -1.000 to 1.500, paired, n=8 items that differ). The interval
  includes zero, so the data cannot show that either system is better."
  with p=0.3657, the same as on an exact 0.3.
- **Breaking.** The bootstrap verdict in `compare_paired` and
  `compare_independent` no longer depends on the unit of the scores. A
  resampled difference that is zero in whole points came out near 1e-17 in
  tenths, so the interval could clear zero and the p-value missed the
  resamples that tie with zero. On ten items scored 5, 8, 8, 5, 7, 8, 5, 2,
  6, 8 and 4, 7, 7, 5, 6, 7, 6, 3, 5, 7 with `seed=0`, both releases print
  "The interval includes zero" with p=0.094. On the same scores divided by
  10, 0.6.0 printed "Difference 0.050 (95% CI: 0.000 to 0.100, paired,
  n=10). System A is higher by this measure." with p=0.0416. It now says the
  interval includes zero, with p=0.094. `audit` gave an info finding on the
  tenths, "The headline margin clears zero", and now gives the critical
  finding the whole points get. A mean or a difference of means within 64
  units in the last place of the largest score is read as zero, which is
  1.4e-14 for scores near 1. A real difference of 1e-12 still shows. Scores
  given as float32 or float16 are read as stored and carry the storage bound
  a later entry describes. In simulations of 1,000 level pairs of systems
  per size, 18 of the 808 samples of 10 items that could be compared changed
  verdict when divided by 10, and 11 of 1,000 at 40 items. None do now.
  Rerun any bootstrap comparison of decimal scores whose interval ended at
  or very near zero.
- **Breaking.** A point estimate that cancels to zero is exactly zero. On
  eight items in tenths with level means, `compare_paired` returned a
  `difference` of 3.469446951953614e-18 and now returns 0.0. The same holds
  for Welch's interval, the signed-rank estimate and the mean in `score_ci`,
  whose bootstrap bounds follow the same rule.
- **Breaking.** The bootstrap in `compare_paired` and `compare_independent`
  refuses scores that differ only by the rounding of a long sum, up to 64
  units in the last place of the largest score. On eight scores of 0.75 plus
  8 to 48 units in the last place, against eight scores of exactly 0.75,
  0.6.0 printed "Difference 0.000 (95% CI: 0.000 to 0.000, paired, n=8).
  System A is higher by this measure." It now raises
  `InsufficientDataError`, "a and b must differ by more than floating-point
  rounding for a bootstrap interval, got differences no larger than 5.33e-15
  on scores as large as 0.75." Check that the two systems' scores are not
  the same numbers worked out two ways.
- **Breaking.** `score_ci`, `compare_paired`, `compare_independent` and
  `audit` read a float32 or float16 score as stored. A stored value that is
  not a whole number can sit up to half a unit in the last place of its type
  from the number the caller meant. Each such score carries that much as its
  storage bound, and whole numbers carry none. Whole numbers stored as
  float32 or float16 therefore give the results their float64 values give. A
  mean, or a difference of means, is read as zero when its size is at most
  the mean bound of the scores in it. This holds for the estimate and for
  each bootstrap resample, which takes its bound from the same draw. The
  signed-rank test gives differences whose bounds overlap one rank, and the
  refusals for differences that are all the same, or that differ only by
  rounding, read the bounds too. The float64 rules above apply as well.
  Equal float32 or float16 values are one score, and different ones are
  different scores, however close. A float32 or float16 value and a wider
  number are one score when the wider number stored in the narrow type gives
  the narrow value. So a float32 0.1 and a float64 0.1 tie, and a float32 or
  float16 array beside a float64 copy of it is tied on every item, as the
  copy is against itself. 0.6.0 widened the stored value with no bound, so
  float32 0.1 was 0.10000000149, and a resample that is zero in tenths came
  out near 1e-8. Ten items scored 0.5, 0.8, 0.8, 0.5, 0.7, 0.8, 0.5, 0.2,
  0.6, 0.8 against 0.4, 0.7, 0.7, 0.5, 0.6, 0.7, 0.6, 0.3, 0.5, 0.7, stored
  as float32, printed "Difference 0.050 (95% CI: -0.000 to 0.100, paired,
  n=10)" with p=0.0776 on 0.6.0 with `seed=0`. With the first system in
  float32 and the second in float64 it printed "System A is higher by this
  measure." with p=0.0422, and `audit` gave the info finding "The headline
  margin clears zero". Both now print "Difference 0.050 (95% CI: 0.000 to
  0.100, paired, n=10). The interval includes zero, so the data cannot show
  that either system is better." with p=0.094, as whole points do, and
  `audit` gives the critical finding "The headline margin does not exclude
  zero". A shift of 0.1 worked out in float32, with the second system's
  scores set to the first system's minus `np.float32(0.1)`, printed
  "Difference 0.100 (95% CI: 0.100 to 0.100, paired, n=10). System A is
  higher by this measure." on 0.6.0. It is now refused as rounding, as the
  same shift in float64 is. Rerun any comparison of float32 or float16
  scores whose interval ended at or very near zero.
- In null simulations of 1,000 level pairs of systems per size with
  `n_boot=1000`, float32 and float16 scores now give the bootstrap verdicts
  whole points give. Whole points cleared zero on 40 of the 808 paired
  samples of 10 items that could be compared, and on 50, 46 and 53 of 1,000
  at 20, 40 and 100 items. Float32 tenths, float32 thirds, float32 multiples
  of 0.07, pandas `Float32` tenths, float16 tenths, and float32 tenths
  beside float64 tenths cleared zero on the same samples, with every p-value
  the same. Independent groups of 10 and 10, 8 and 15, and 30 and 30 matched
  whole points the same way. On 0.6.0, float32 tenths gave a different
  verdict from whole points on 21, 12, 12 and 8 of the paired samples at
  those sizes. Float16 tenths cleared zero where whole points did not on 14,
  12, 10 and 9, and float32 thirds cleared zero on 62, 60, 59 and 59.
  Float16 tenths on a few hundred items or more are the exception a later
  entry describes.
- float32 and float16 values are read as stored from arrays, Series, pandas
  `Float32` columns, categorical columns with float32 categories, masked
  arrays, 0-d arrays, an `array.array("f")`, a `memoryview` of a float32 or
  float16 array, and lists or tuples of numpy values, alone or beside plain
  floats. Each gives the result the plain numpy array gives, and `audit`
  gives the findings a direct call gives. On the ten items above every one
  of them now gives p=0.094. A DataFrame column built from a list that mixes
  np.float32 and float64 values is a float64 column, since pandas widens the
  float32 values when it builds the frame. A float32 0.7 and a float64 0.7
  in such a column are then two values, as on 0.6.0. Build the column with
  `dtype=object`, or give every value one type.
- **Breaking.** The storage bound cannot tell which values a type holds
  exactly. Where scores step by only a few units in the last place of their
  type, a mean or a difference within the bound reads as zero. Half points
  near 1e6 are exact in float32, which steps by 0.0625 there. Twenty items
  alternating 1e6 + 0.5 and 1e6 + 1, against twenty with nine at 1e6 + 1 and
  eleven at 1e6 + 0.5, differ by 0.025 on average. Each score that is not a
  whole number carries a bound of 0.03125 and a whole number carries none,
  so the two groups' mean bounds add to 0.0328. Stored as float32,
  `compare_independent` with `method="t"` now prints "Difference 0.000 (95%
  CI: -0.164 to 0.164, independent, n=40)" with p=1.0. 0.6.0 gave a
  difference of 0.025 with p=0.759 there, as the float64 values still do.
  Whether such a difference reads as zero depends on how many scores are
  whole numbers, and for paired items on how many items tie, since a tie
  carries no bound. With seven and eight scores that are not whole numbers
  in place of ten and eleven, the bounds add to 0.0234, and float32 gives
  "Difference 0.025 (95% CI: -0.134 to 0.184, independent, n=40)" with
  p=0.752, as float64 does. A mean of float16 halves near 512, or of float16
  multiples of 2^-20, can be zeroed the same way. So can bootstrap resamples
  of float16 tenths on a few hundred items or more. A float16 tenth carries
  a bound of up to 2.4e-4, and from a few hundred items on the mean bound is
  larger than the smallest step a resample mean can take. Two groups of 400
  whole points from 1 to 9, drawn with `default_rng(92)`, divided by 10 and
  stored as float16, printed "Difference 0.040 (95% CI: 0.000 to 0.075,
  independent, n=800). System A is higher by this measure." with p=0.05 on
  0.6.0 with `seed=92`, as whole points and float64 tenths do. They now
  print "The interval includes zero" with p=0.052. Float32 tenths still give
  p=0.05 there. A float32 tenth below 1 carries at most 3e-8, so a mean of
  float32 tenths one step from zero, 0.1 / n, still reads as a difference on
  1,600,001 scores in `score_ci` and on 800,001 paired items in
  `compare_paired`. Pass such scores in float64.
- `score_ci` with `method="t"` on a million distinct float32 scores takes
  about 0.15 seconds, and `compare_independent` with `method="t"` about 0.3
  seconds. 0.6.0 took about 0.02 and 0.2 on the same machine. A list of a
  million np.float32 values takes about 1.5 seconds, where 0.6.0 took 0.3,
  since each value is read with its type. With `n_boot=200` the bootstrap
  takes about 8 seconds in `score_ci`, 9 in `compare_paired` and 17 in
  `compare_independent`, where 0.6.0 took about 17, 6 and 14. Pass a numpy
  array in place of a list of numpy values when that matters.
- **Breaking.** The Wilson interval's ends are exact. On 10 passes out of
  10, `score_ci` returned a `ci_high` of 0.9999999999999999, and on 7
  failures out of 7 a `ci_low` of 2.7755575615628914e-17. They are now
  exactly 1.0 and 0.0. The consistency interval in `position_bias` gets the
  same fix.
- **Breaking.** Every public function that takes `confidence` or `seed`
  checks both before anything runs, with one shared check. That is
  `score_ci`, `compare_paired`, `compare_independent`, `rater_agreement`,
  `cohens_kappa`, `fleiss_kappa`, `judge_validation`, `bradley_terry`,
  `position_bias` and `length_bias`. `confidence="0.95"` raised "TypeError:
  '<' not supported between instances of 'int' and 'str'" and now raises
  "confidence must be in (0, 1), got '0.95', which is not a number. Pass the
  level as a number, such as 0.95". `seed` must be None, a non-negative
  whole number, or a numpy `SeedSequence`, `BitGenerator` or `Generator`.
  On 0.6.0, `seed=-1` raised numpy's "ValueError: expected non-negative
  integer" in `rater_agreement`, `judge_validation` and `bradley_terry`, and
  `seed=1.5` raised "TypeError: SeedSequence expects int or sequence of
  ints for entropy not 1.5". `seed=True` and `seed=[1, 2]` ran,
  `method="wilson"` ignored `seed=-1`, and `position_bias`, which draws
  nothing, ignored every seed. Each now raises, as in "seed must be None or
  a non-negative whole number, got True. Pass an int such as 0 for results
  that reproduce, or None for fresh resamples on every run", for every
  method. A numpy integer seed prints as the number it holds, so
  `np.int64(-2)` prints as -2.
- A float32 or float16 `confidence` is read as the decimal its own type
  prints, in every function. `np.float32(0.9)` is 0.9 in the result's
  `confidence`, in the interval and in the summary. 0.6.0 kept
  0.8999999761581421 in the field and in the arithmetic. A result built by
  hand with a float32 level prints it at float32 precision too, as "90%
  CI" where the float64 value would print "89.99999761581421% CI". A
  Python float still prints exactly as given.
- Every function that takes `confidence` reads a `Fraction`, a `Decimal`
  or a float64 as the nearest float, and a float32 or float16 as the entry
  above says. The result's `confidence` is a Python float.
  `confidence=Fraction(19, 20)` raised a `TypeError` on 0.6.0 in
  `score_ci`, `compare_paired` and `compare_independent` with every
  method. It read "TypeError: ufunc 'ndtri' not supported for the input
  types", or the same for 'isnan' with a bootstrap and 'stdtrit' with the
  t method. `rater_agreement`, `bradley_terry` and `judge_validation`
  raised the same for 'isnan' whenever they resampled. `audit` raised
  whenever a check built an interval at that level, which is every check
  on scores, and the agreement and judge checks when they resampled. Its
  position and length checks took no level on 0.6.0 and ran. Each now
  gives the result 0.95 gives, and so do `cohens_kappa`, `fleiss_kappa`,
  `position_bias` and `length_bias`, which take `confidence` from 0.7.0.
  The range is checked on the float, so a level that rounds to 1.0 as a
  float, such as `Fraction(10**20 - 1, 10**20)`, is refused as out of
  range.
- The bootstraps in `score_ci`, `compare_paired` and `compare_independent`
  draw their resamples in blocks of rows when one draw would pass 2**24
  index cells. One million items with the default `n_boot=10000` asked for
  a 74.5 GiB index matrix and raised `MemoryError`. They now run, at about
  32 ms per resample, so about 5 minutes in all, with a peak of about 270
  MB per block. Results are identical for every size that worked before.
- **Breaking.** Welch's interval in `compare_independent` with both groups
  constant raised "ZeroDivisionError: float division by zero". It now
  raises `InsufficientDataError`, "a and b must not both be constant for
  the t method", with the reason. One constant group beside a varying one
  computes, with no warning. The t refusals for one item, in `score_ci` and
  `compare_independent`, and for constant scores in `score_ci`, raised a
  plain `ValueError` and now raise `InsufficientDataError`, which is still a
  `ValueError`.
- **Breaking.** `compare_independent(method="t")` refuses 0/1 data in both
  groups. On two groups of 20 it printed "Difference 95.0% (95% CI: 84.5% to
  105.5%, independent, n=40)", an interval past 100%. It now raises
  "a and b must be continuous scores for the t method, got 0/1 data in
  both", and points to `method="score"`, which `auto` already picks for 0/1
  data.
- **Breaking.** `score_ci`, `compare_paired` and `compare_independent` take
  one score per item and refuse anything else. A 3 by 2 array of 0/1 scores
  printed "66.7% pass rate (95% CI: nan%-nan%, n=3)". It now raises "scores
  must be one-dimensional, one score per item, got an array of shape (3,
  2)", with what to do. A column of shape (n, 1) is refused too, although
  0.6.0 read it correctly. `score_ci` on a (4, 1) array printed "Mean score
  0.475 (95% CI: 0.200-0.775, n=4)" and now raises "... got an array of
  shape (4, 1)". Flatten such a column with `.ravel()` before the call.
  DataFrames and scalars are refused the same way. In `score_ci`,
  `compare_paired` and `compare_independent` a generator or an iterator
  raised "TypeError: float() argument must be a string or a real number, not
  'generator'" and now raises "scores must be a list, tuple, 1-D array or
  pandas Series, one score per item, got a generator. Read it into a list
  first, for example with list()". Another iterator is named by its type
  with the article it takes, such as "got an enumerate". A score that is
  itself a list, a tuple or an array is named the same way, as in "scores
  must be one-dimensional, one score per item, got a nested sequence at
  position 0, an ndarray of length 2. Reduce each item to one score before
  the call". 0.6.0 raised numpy's "setting an array element with a sequence"
  for each of the three. The judge and kappa functions read a generator
  once, as described below. A numpy masked array with masked entries is
  refused like a NaN, by position, in `score_ci`, `compare_paired`,
  `compare_independent` and `audit`. 0.6.0 counted the hidden values, so
  `[1, 0, 1]` with the middle one masked printed "66.7% pass rate (95% CI:
  20.8%-93.9%, n=3)". It now raises "scores must be finite numbers, got 1
  missing or infinite value, at position 1. Drop or fill that item before
  computing an interval". A masked array with nothing masked is read as its
  data. Strings are never read as scores, so `["0", "1", "1"]`, which
  printed "66.7% pass rate", now raises and says to convert the column with
  `pd.to_numeric`. A string held in a 0-d array, such as `np.array("1")`, is
  refused the same way, where 0.6.0 read it as the number 1. A number held
  in a 0-d array is read as that number, as on 0.6.0. A masked one is
  refused as missing, where 0.6.0 added numpy's UserWarning to the refusal.
  `pd.NA` raises a `ValueError` with its position, where it raised a
  `TypeError`. Booleans still read as 0 and 1, and numpy scalars, `Fraction`
  and `Decimal` are still accepted. `audit` refuses the same inputs with
  "scores for <name> must ...", including generators, maps and dict views,
  which 0.6.0 accepted there, and refuses two system names that read the
  same as text, such as `1` and `"1"`, which 0.6.0 silently merged.
- **Breaking.** `audit` refuses scores given as a generator, a map or a dict
  view such as `d.values()`. 0.6.0 read them and gave the same report as for
  a list. For a values view the message reads "scores for new must be a
  list, tuple, 1-D array or pandas Series, one score per item, got a dict
  view, dict_values. Pass list(...) of it instead. That reads it in the
  dict's own order, so check that this is the item order". A keys view is
  told "It holds the dict's keys, such as item ids, and no scores. Pass
  list(...) of the dict's values() instead." An items view is told "It holds
  (key, score) pairs, one per item. Pass list(...) of the dict's values()
  instead." On 0.6.0 `audit` read the ids in a keys view as scores and
  raised an IndexError on an items view. `score_ci`, `compare_paired` and
  `compare_independent` raised a `TypeError` on a dict view and now raise
  the same `ValueError` in words. Pass a list, such as `list(d.values())`.
- **Breaking.** `audit` refuses system names that are empty or only
  whitespace, and names that match once leading and trailing whitespace is
  removed. 0.6.0 titled a score finding for the name `""` "Score interval
  for " with nothing after it, and for `"A"` beside `"A "` it printed "the
  margin between A and A ", which Markdown shows as two names alike.
  `audit(scores={"": a, "old": b})` now raises "system names must not be
  empty or only whitespace, got ''. Name each system with the text the
  report should print for it". `"A"` beside `"A "` raises "system names
  must stay distinct once leading and trailing whitespace is removed, got
  'A' and 'A ', which both read as 'A'. Rename one of them". A single name
  with outer whitespace and no such twin is kept as given. The names are
  checked before the item order, so no refusal prints a blank name.
- **Breaking.** Scores too large to compute with raise `ValueError`. Scores
  near 1e308 printed "Mean score inf (95% CI: nan-nan, n=4)". They now raise
  "scores must be small enough to compute with in floating point", and say
  to divide by a constant. An integer too large for a float, such as
  10**400, raised "OverflowError: int too large to convert to float" and
  now raises the same `ValueError`, "... got a number too large for a float
  at position 1. Divide the scores by a constant and scale the result
  back". `ComparisonResult.crosses_zero` is True for an
  interval with a NaN or infinite bound, where it was False, so a missing
  interval can never read as clearing zero.
- **Breaking.** `compare_paired(method="wilcoxon")` with every item tied
  printed "Difference 0.000 (95% CI: 0.000 to 0.000, paired, n=0)". Its
  bounds are now NaN and the summary reads "Every item tied, so the
  signed-rank test and its interval have nothing to rank (paired, n=0)."
  Code that read the bounds as 0 should check `crosses_zero`, which is True
  here, or test the bounds for NaN.
- **Breaking.** `compare_paired(method="wilcoxon")` reads items tied up to
  floating-point rounding the same way as exact ties when every item ties.
  `compare_paired([0.1 + 0.2] * 10, [0.3] * 10, method="wilcoxon")` raised
  "wilcoxon needs at least 3 distinct non-zero differences between the two
  systems and got 1." on 0.6.0, while the same items written as 0.3 gave
  the all-tied result. Both now give "Every item tied, so the signed-rank
  test and its interval have nothing to rank (paired, n=0)." The refusal
  for one or two distinct differences is now `InsufficientDataError`,
  which is still a `ValueError`. Its last sentence read "Use
  method='mcnemar' for 0/1 data, or method='bootstrap' otherwise" even
  where the bootstrap refuses the same items. It now points to
  `method="mcnemar"` for 0/1 data, to `method="bootstrap"` when the
  bootstrap runs on these items, and otherwise says "The bootstrap would
  refuse these items too" and why, such as "since they differ on 5 items
  and a paired interval at 95% needs 6. Score more items".
- **Breaking.** `ComparisonResult.summary()` names the system on the side
  of zero its interval sits on. It used the sign of the point estimate,
  which with very few resamples can sit outside the interval.
  `compare_paired(a, b, n_boot=2, seed=1)` on ten items printed
  "Difference -0.001 (95% CI: 0.001 to 0.006, paired, n=10). System B is
  higher by this measure." It now says "System A is higher by this
  measure.", adds the sentence about too few resamples, and says the
  bootstrap test and the interval disagree about zero.
- **Breaking.** Every function that takes `n_boot` checks it the same way
  and says what to pass. `n_boot=0` in `score_ci` raised "IndexError: index
  -1 is out of bounds" and now raises "n_boot must be at least 1, got 0.
  Pass a resample count such as 1000". `True`, floats and strings are
  refused, where some were accepted. `judge_validation(n_boot=-1)` returned
  NaN bounds silently and now raises. The check runs even for methods that
  do not resample. `n_boot=0` still means no interval in `judge_validation`
  and `bradley_terry`.
- **Breaking.** Nominal labels are compared exactly as given. 0.6.0 read
  them through `float`, so "1" and "01" were the same category and a
  rating table with 60% raw agreement gave alpha 1.000. The same table now
  gives alpha 0.387, Cohen's kappa 0.429 and Fleiss' kappa 0.355. A column
  that mixes text with other types, or booleans with numbers, is refused
  with an example of each, where `1` and `"1"` used to merge. An empty
  string is refused as a rating, since `None` or NaN marks a missing one.
  Ordinal and interval levels still read numbers. `judge_validation`
  follows the same rule, and its accuracy at the ordinal and interval levels
  compares numbers the way alpha does, so "01" against "1" counts as a
  match there. On labels where that was the only kind of difference,
  ordinal accuracy rose from 0.667 to 1.0, beside an alpha of 1.0.
  A `human_baseline` whose ratings are text is refused the same way beside
  numeric judge labels, whether the ratings are plain strings or held in 0-d
  arrays. On 8 items where the judge matched every label, a baseline holding
  those labels as strings gave a judge-human alpha of 1.0 on 0.6.0.
- **Breaking.** Alpha is undefined when every rating that can be compared is
  the same value, and that is now counted exactly. Ratings that were all
  0.1 at the interval level gave "Krippendorff's alpha 1.000 (95% CI: 1.000
  to 1.000, ...)" and the verdict that the data were reliable. Alpha is now
  NaN, and the summary says it is undefined and is not perfect agreement.
  Test `alpha` for NaN before comparing it with a threshold.
- **Breaking.** When every item graded more than once carries the same
  ratings, every resample is the same data. 0.6.0 printed "Krippendorff's
  alpha -0.917 (95% CI: -0.917 to -0.917, ...)" and placed that point
  against the lines. The bounds are now NaN, `identical_items` is True, and
  the summary says "There is no interval." with the reason.
  `judge_validation` does the same. No resample can move alpha then, so
  the summary still reads it against the lines. Such items give a negative
  alpha, and the summary says "The alpha itself sits below 0.667, the
  conventional floor for drawing any conclusion from coded data." It never
  says the data "does not mean it falls short". For a judge that inverts
  every label on 40 items, 0.6.0 printed "(95% CI: -0.975 to -0.975, ...)"
  and "The whole interval sits below 0.667". The summary now prints "There
  is no interval on that alpha." with the reason, "Plain accuracy is
  0.0%.", and that sentence. With the interval switched off it first says
  every resample would be the same data.
- **Breaking.** Infinite and NaN ratings are refused at the ordinal and
  interval levels. At ordinal an `inf` was ranked as the top category and
  gave an alpha of 0.781. It now raises "rating must be finite numbers at
  level='interval'" or the same at ordinal, with the first bad value. At
  the nominal level `inf` is still a label like any other. Leave a rating
  out, or use None, when it is missing.
- **Breaking.** Missing, empty and mixed-type ids are refused.
  `rater_agreement` gave a wrong item count when an `item_id` was missing,
  with no warning. It now raises "<column> must not be missing", with the
  row count. `position_bias` read a `None` in `pair_id` as one more pair,
  and raised a `TypeError` on `pd.NA`. It now raises "comparisons has no
  pair_id in 1 of 3 rows, at index 2", and refuses missing `option_a` and
  `option_b` the same way. `judge_validation` refuses missing slice labels
  and slices of mixed types, where a NaN slice got a row of its own. A
  missing winner in `position_bias` is still a tie. Ids that mix strings
  with other types are refused in `pair_id`, in the option columns read
  together, in the `item_id` and `rater_id` columns of `rater_agreement` and
  `fleiss_kappa`, in `bradley_terry`'s `item_id` and in the `item_ids` and
  id columns of a `human_baseline`, as their own entries describe.
- Several refusals cut the example they quote to 40 characters, the last
  three of them dots. They are the refusals for ids, labels or outputs that
  mix strings with other types, for an id or rating that cannot be a key,
  such as a list, and for a rating that is not finite. A column of answer
  texts passed by mistake does not put whole answers into the message.
  A value that is not a string, such as bytes or a tuple, is cut as it
  prints. A 3,528-byte answer beside text answers in `position_bias` reads
  "b'Answer 0 from the ward log. more te... (bytes)". Answer texts passed as
  `item_id` beside whole-number ids, in `rater_agreement` or
  `bradley_terry`, raise "item_id must not mix strings with other types, got
  'Answer 0 from the ward log. more text...' (str) and 1 (int). Convert the
  column to one type, so that the same id cannot end up as two different
  ones." A cut value that ends a sentence ends it with the three dots of the
  cut, and no full stop is added, as in "the first [0, 1, 2, 3, 4, 5, 6, 7,
  8, 9, 10, 11... Convert each rating to a string or a tuple first." This
  holds in `position_bias` and `length_bias` too, as in "nor (1, 2, 3, 4, 5,
  6, 7, 8, 9, 10, 11, 1... Leave winner empty to record a tie."
- **Breaking.** `position_bias` refuses a `pair_id` that covers more than
  one pair of outputs. Rows that share an id are read as repeats of one
  pair, so 0.6.0 merged different pairings. One study used `pair_id` set to
  the prompt, on 30 prompts that each held A against B, A against C and B
  against C in both orders, with a judge that flipped on the last two. 0.6.0
  printed "30 of 30 pairs were run in both orders, so this reports the
  consistency rate. The judge named the same output under both orderings on
  100.0% of 30 pairs (95% CI: 88.6% to 100.0%). It never flipped, so there
  is no direction to test and nothing here points at position." It now
  raises "pair_id must stand for one pair of outputs, and 30 of 30 ids cover
  more than one. Pair 'q0' holds 'A' against 'B' and 'A' against 'C'. Rows
  that share a pair_id are read as repeats of one pair. Give each pairing
  its own id, such as the prompt id joined to the two option names." Each
  option in the message is cut to 40 characters, so whole answers used as
  options stay readable. Two options that read the same once cut are shown
  again from 17 characters before the first character where they differ.
  Give each pairing its own id.
- **Breaking.** `position_bias` refuses a `pair_id` column that mixes
  strings with other types. It reads `option_a` and `option_b` together and
  refuses a mix there too. 0.6.0 read the id 0 and the id '0' as two pairs.
  On 40 pairs run in both orders, with whole-number ids on one order and the
  same ids as strings on the other, 0.6.0 printed "Each pair was judged
  once, so this reports the position-A win rate. Position A won 80.0% of 80
  judgements (95% CI: 69.6% to 88.1%, exact binomial p=0.0000). The interval
  clears 50%, so the judge favours whichever output it sees first." It now
  raises "pair_id must not mix strings with other types, got '0' (str) and 0
  (int). Convert the column to one type, so that the same id cannot end up
  as two different ones." Options given as numbers in one column and strings
  in the other raise "option_a and option_b must not mix strings with other
  types", which 0.6.0 accepted. The answer it quotes is cut to 40
  characters. Convert the columns to one type.
- **Breaking.** `position_bias` counts one judgement from each pair when
  each pair was judged once in random order, as it already did for pairs run
  in both orders. It takes the first judgement of each pair that picked a
  side and leaves out the repeats, since repeats of one pair are not
  independent. 0.6.0 counted every row. Take 5 pairs, each judged 8 times
  and won by position A every time. 0.6.0 printed "Each pair was judged
  once, so this reports the position-A win rate. Position A won 100.0% of 40
  judgements (95% CI: 91.2% to 100.0%, exact binomial p=0.0000). The
  interval clears 50%, so the judge favours whichever output it sees first."
  `audit` gave a warning titled "The judge favours whichever answer it reads
  first". It now prints "This counts one judgement from each pair and
  reports the position-A win rate. Position A won 100.0% of 5 judgements
  (95% CI: 47.8% to 100.0%, exact binomial p=0.0625)." It says the check
  could not test position and ends "35 repeat judgements of pairs already
  counted were left out, since repeats of one pair are not independent."
  `audit` gives "The position check could not be made on this data". The new
  `n_repeats` field counts the judgements left out. `n_judgements` no longer
  counts them, so here it fell from 40 to 5. A study run in both orders adds
  the same sentence when a pair it scored, one with a decisive judgement in
  each order, has more than two decisive judgements, and its `n_judgements`
  falls by the count past those two. Ties are not counted as repeats, and
  neither are repeats of a pair never judged both ways. Counting rows raised
  false alarms. On 12 pairs each judged 8 times by a judge with no position
  effect, counting rows reported an effect in 151 of 400 simulated frames,
  and counting pairs in 21. Judge more pairs instead of repeating the same
  ones.
- When `position_bias` refuses a winner that was not on offer, it cuts each
  value it quotes to 40 characters, as its other refusals do. 0.6.0 quoted
  the pair id, the winner and both options in full. With three answers of
  3,028 characters as the two options and the winner, the message ran to
  9,215 characters. It now runs to 251 and reads "comparisons has a winner
  that was not on offer: pair 'q0' names 'Answer 2 from the ward log. more
  text...', which is neither 'Answer 0 from the ward log. more text...' nor
  'Answer 1 from the ward log. more text...'. Leave winner empty to record a
  tie." Short values are quoted as before.
  A winner that reads the same as an option once cut is shown again from 17
  characters before the first character where the two differ. A winner that
  is `option_a` without its closing newline reads "names 'The patient should
  take 5 mg of drug ... a day with food.', which is neither 'The patient
  should take 5 mg of drug ... a day with food.\n' nor 'The patient should
  stop drug X at onc...'". The refusal for an output set against itself cuts
  a long pair id the same way. 0.6.0 quoted it in full.
- When `bradley_terry` refuses a winner that was not on offer, it cuts each
  value it quotes to 40 characters, as `position_bias` does. 0.6.0 quoted
  the item id, the winner and both models in full. With three answers of
  3,028 characters passed as the two models and the winner, the message ran
  to 9,224 characters. It now runs to 260 and reads "comparisons has a
  winner that was not on offer: item 'q0' names 'Answer 2 from the ward log.
  more text...', which is neither 'Answer 0 from the ward log. more text...'
  nor 'Answer 1 from the ward log. more text...'. Use 'tie' or leave it
  empty to record a tie." A winner that reads the same as a model once cut
  is shown again from 17 characters before the first character where the two
  differ. The refusal for a model set against itself cuts a long item id and
  model name the same way. Short values are quoted as before.
- **Breaking.** `cohens_kappa` drops an item when either rating is missing,
  and counts the dropped items in `n_dropped` and the summary. 0.6.0 read
  NaN as a category of its own. When no item is left it raises
  `InsufficientDataError`. To count a missing rating as a category, write it
  as a label such as "none" before the call.
- **Breaking.** `length_bias` reports why a fit has no finite slope. A judge
  that picked the longer answer on all 100 pairs printed "No judge
  preference model: length difference splits the outcome perfectly, so the
  coefficient is unbounded (100 pairs)." It now has `status`
  "complete_separation" and `separation_direction` 1, and its summary opens
  "The judge preference model has no finite slope (100 pairs)." and says
  "That is an association. It does not show that length caused the
  choice." Lengths that are NaN, infinite or negative are now refused with
  the row number. 0.6.0 fitted negative lengths as if they were real, so
  `length_bias([1, 0, 1, 0, 1], [[1, 2], [3, -1], [1, 2], [2, 1], [5,
  3]])` printed "Judge preference against length: 2 characters of extra
  length multiplies the odds the judge picks that answer by 0.13 ...". It
  now raises "lengths must not be negative, got -1.0 in row 1 counting from
  0. A length counts the characters in one answer, so check that a
  difference was not passed in place of a length." A NaN in the same place
  printed "No judge preference model: the fit did not converge (5 pairs)."
  and now raises "lengths must be finite, got nan in row 1 counting from 0.
  Drop each such pair from every argument, or give its length." Missing
  picks and non-numeric lengths are refused too. Two pairs now report
  `too_few_pairs`. Slopes on data that fit are unchanged. Their intervals
  and p-values change as the entry on the profile likelihood interval
  describes.
- **Breaking.** `length_bias` says when a fit that splits the pairs could
  come from chance. The new `separation_p_value` and
  `disagreement_separation_p_value` give the exact chance that a judge that
  ignores length splits the pairs as cleanly as the fit did, given how
  often it picked A. When that chance is above 1 minus the confidence, the
  summary gives it and says the data cannot show that the choices, or the
  disagreements, follow length. Five pairs where the judge picked the
  longer answer every time give p=0.2000. With distinct length differences
  a separated fit can count at 95% only from 8 pairs, and at 8 only when
  the judge picked each of A and B at least 3 times. `audit` reads this as
  described under Changed.
- **Breaking.** `length_bias` accepts True and False picks as Python, numpy
  or pandas nullable booleans, read as 1 and 0. 0.6.0 refused numpy
  booleans with "preferences must take exactly two values, either 0 and 1
  or 'A' and 'B', where 1 and 'A' mean the first option. Got ['False',
  'True']." The refusal for other values now names "0 and 1, True and
  False, or 'A' and 'B'".
- **Breaking.** `length_bias` refuses `lengths` given as a generator, or
  another single object, with a `ValueError` that says what to pass. 0.6.0
  raised "TypeError: float() argument must be a string or a real number, not
  'generator'". It now raises "lengths must have two columns, one per
  option, got a generator. Pass a list with the two lengths of each pair, or
  an (n, 2) array." Pass `list(...)` of the generator.
- **Breaking.** `length_bias` refuses a length given as bytes. 0.6.0 read
  b'11111' as the number 11111. On 40 pairs with lengths between 100 and 400
  characters, where the judge picked the longer answer on 87.5% of pairs,
  0.6.0 printed "121 characters of extra length multiplies the odds the
  judge picks that answer by 9.88 (95% CI: 2.40 to 40.74, p=0.0015, 40
  pairs)". With one length given as b'11111' it printed "1747 characters of
  extra length multiplies the odds the judge picks that answer by 0.79 (95%
  CI: 0.32 to 1.91, p=0.5950, 40 pairs)" and "The interval includes an odds
  ratio of 1". It now raises "lengths must be numbers, got the bytes
  b'11111' in row 3 counting from 0. Bytes are never read as numbers. Count
  the characters in each answer and pass the counts." A numpy bytes value
  and a whole array of bytes, which 0.6.0 also read as numbers, are refused
  the same way. So are a bytearray, a memoryview of bytes and an array of
  bytes inside a row, which 0.6.0 refused with a numpy error about an
  inhomogeneous shape. A numpy void that holds bytes, such as
  `np.void(b'11111')`, was read as 11111 on 0.6.0, and so were a 0-d array
  that holds one and a memoryview of a 0-d array of bytes or of voids. They
  now get the same refusal. So do a one-element array of voids and a
  memoryview of a one-element array of bytes or of voids, which 0.6.0
  refused with the numpy error. Pass each length as a number.
- **Breaking.** `length_bias` refuses a length given as a string, whatever
  it spells, as `score_ci` refuses a score given as one. 0.6.0 read '11111'
  as the number 11111. On the 40 pairs in the entry above, one length given
  as '11111' or `np.str_('11111')` printed "1747 characters of extra length
  multiplies the odds the judge picks that answer by 0.79 (95% CI: 0.32 to
  1.91, p=0.5950, 40 pairs)". It now raises "lengths must be numbers, got
  the string '11111' in row 3, column 0, counting from 0. Strings are never
  read as lengths, '1' included. Pass the counts as numbers." Lengths held
  wholly as text, such as a frame whose two columns hold '355' and the like,
  gave the result of the numbers on 0.6.0. They now raise "lengths must be
  numbers, got the string '355' in 40 of 40 rows, the first in row 0,
  columns 0 and 1, counting from 0. ..." The same holds in either column for
  lists, tuples, numpy arrays of fixed-width or variable-width strings,
  object arrays, 0-d arrays, numpy strings, a string array inside a row, and
  pandas object, string and categorical columns. 'nan', which 0.6.0 read as
  a missing length and reported as "the fit did not converge", and '-5',
  which it fitted as a negative length, are refused as strings too. `audit`
  passes the same refusal on. Convert the lengths to numbers first, for
  example with `pd.to_numeric`.
- **Breaking.** `length_bias` names a length it cannot read by its type,
  with the row, when the value would print as a memory address, in angle
  brackets, over several lines, or not at all. 0.6.0 raised "TypeError:
  float() argument must be a string or a real number, not 'object'" for
  `object()` in row 3, and the same error ending "not 'type'" for a class
  such as `int`. They now raise a `ValueError`, such as "lengths must be
  numbers, got a value of type object in row 3 counting from 0. Count the
  characters in each answer and pass the counts." A
  `memoryview(np.array([11111.0]))` in a row, which 0.6.0 refused with
  numpy's error about an inhomogeneous shape, now gets "lengths must be
  numbers, got a value of type memoryview in row 3 counting from 0. ..."
  Python's `float()` reads a value that has no `__float__` and exposes a
  buffer as the text of its raw bytes. So on the same 40 pairs 0.6.0 read
  `ctypes.c_int32(875770417)`, whose four bytes spell '1234', as a length of
  1234 and printed "218 characters of extra length multiplies the odds the
  judge picks that answer by 2.04 (95% CI: 0.72 to 5.79, p=0.1784, 40
  pairs)". A memoryview, an `array.array` and a ctypes value in a row are
  now refused by their type, as in "lengths must be numbers, got a value of
  type c_long in row 3 counting from 0. ..." on Windows, where ctypes calls
  that type c_long. Those that hold bytes, such as `array.array('B',
  b'11111')` and a ctypes char array, get the refusal for bytes. Pass each
  length as a plain number. A whole `lengths` given as one memoryview of a
  2-D array of numbers is read as that array, as on 0.6.0.
- **Breaking.** `length_bias` refuses a length too large for a float with a
  `ValueError` that names the row. `length_bias([1, 0, 1, 0, 1], [[1, 2],
  [10**400, 1], [1, 2], [2, 1], [5, 3]])` raised "OverflowError: int too
  large to convert to float" on 0.6.0. It now raises "lengths must be
  finite, got a number too large for a float in row 1 counting from 0. Drop
  each such pair from every argument, or give its length." A `Fraction` that
  large, which raised another `OverflowError`, is refused the same way.
  Catch `ValueError` where you caught `OverflowError`.
- `length_bias` gives the count and at most three examples when it refuses
  picks, each cut to 40 characters. 5,000 answer texts passed as
  `preferences` raised a `ValueError` of 2,080,117 characters on 0.6.0,
  since it listed every distinct value in full. It now raises "preferences
  must take exactly two values, either 0 and 1, True and False, or 'A' and
  'B', where 1, True and 'A' mean the first option. Got 5,000 distinct
  values, such as 'Answer 0000 said more said more said ...', 'Answer 0001
  said more said more said ...' and 'Answer 0002 said more said more said
  ...'." A length that is not a number is cut the same way when it is
  quoted. Examples that read the same once cut are shown again from 17
  characters before the first character where they differ.
- **Breaking.** `detectable_effect` and `min_sample_size` refuse bad inputs
  with a `ValueError` that says what to pass. `detectable_effect(nan)`
  raised "cannot convert float NaN to integer" and now raises "n must be a
  finite whole number of items, got nan". `baseline=True` was read as a
  rate of 1 and is now refused. Strings, which raised a `TypeError`, now
  raise a `ValueError`. A `Decimal` is read as the float it holds, as a
  `Decimal` confidence is in the module functions. On 0.6.0
  `power=Decimal("0.8")` raised "TypeError: ufunc 'ndtri' not supported
  for the input types" and a `Decimal` baseline raised "TypeError:
  unsupported operand type(s)". Both now give the same result as the
  float. A `Decimal` discordance rate works as it did on 0.6.0.
- **Breaking.** `detectable_effect` answers for item counts past what an
  int64 holds. `detectable_effect(10**30)` raised "TypeError: loop of ufunc
  does not support argument 0 of type int which has no callable sqrt
  method" and now returns a difference of 1.5344914207335031e-15. On an
  independent design every count past about 8e24 returned 1e-12, the floor
  of the search, so `detectable_effect(10**30, paired=False)` gave 1e-12
  where the answer is 2.80158521811297e-15. A difference below 1e-6 is now
  solved on a log scale, to a relative tolerance. At 10**22 items 0.6.0 was
  off by 0.007%. A difference above 1e-6 gets the same answer as before. On
  a 50% baseline that covers every eval under about 7.8e12 items. A count
  too large for a float, such as 10**400, raised `OverflowError` and
  now raises "n must be small enough to compute with in floating point,
  got a whole number too large for a float. No eval runs that many items,
  so check how n was computed". `Decimal("1e400")` and `Fraction(10**400)`
  raised the same `OverflowError` and now get the same message. A
  negative count is too few items whatever its type and size. On 0.6.0
  -10**400, `Decimal("-1e400")` and `Fraction(-10**400)` got "n must be
  at least 2 items, got" followed by all 401 digits, and -10**5000 raised
  "ValueError: Exceeds the limit (4300 digits) for integer string
  conversion". Each now raises "n must be at least 2 items, got a negative
  whole number too large for a float. One item leaves nothing to
  compare."
  `min_sample_size(1e-160)` raised "OverflowError: cannot convert float
  infinity to integer" after a RuntimeWarning. A difference so small that
  the items it needs are too many for a float now raises "mde must be
  large enough to compute with in floating point, got 1e-160. Finding a
  difference that small would take more items than a float can hold. No
  eval runs that many items, so check how mde was computed", with no
  warning. An alpha so small that 1 - alpha / 2 rounds to 1 in floating
  point makes the test's critical value infinite.
  `min_sample_size(0.05, alpha=1e-17)` and `detectable_effect(500,
  alpha=1e-17)` raised "OverflowError: cannot convert float infinity to
  integer", and both now raise "alpha must be large enough to compute with
  in floating point, got 1e-17. At a level that small, 1 - alpha / 2
  rounds to 1, so the test's critical value is infinite and no size or
  difference can be worked out. No eval tests at a level that small, so
  check how alpha was computed".
- **Breaking.** `detectable_effect` no longer reports a difference in
  reach on a paired eval too small for any difference to reach the power.
  Solving Connor's power formula for the difference squares it, and the
  square has a second root, where the power is 1 minus the power asked
  for. Above a power of a half, on an eval of at least z^2 - z_beta^2 and
  at most z^2 pairs, that was the root returned. Here z is the test's
  critical value and z_beta the normal quantile at the power. z^2 is 6.6
  at a 1% level and 3.8 at a 5% level. On such an eval no difference of
  any size reaches the power. On fewer pairs the answer was already NaN.
  `detectable_effect(5, discordance_rate=1.0, power=0.9, alpha=0.01)`
  returned `attainable=True` and a difference of 0.8838, where Connor's
  formula gives a power of 0.100, and the summary said "the smallest
  difference it could have found is 88.4 points". It now returns
  `attainable=False` and a difference of NaN, and the summary says "No
  difference reaches 90% power at this size. That holds at every
  discordance rate, since 5 pairs are too few for any difference to reach
  it." `audit` carries that summary in its power finding, so on 5 pairs
  that all disagree, with a 90-point effect at 90% power and a 1% level,
  it no longer quotes 88.4 points. The wrong root affected no eval at 80%
  power and a 5% level. Below a power of a half the root returned was
  already the right one. 0.6.0 had the same bug.
- **Breaking.** `min_sample_size` never sizes a paired eval below the fewest
  discordant pairs the shipped test can reject on, and `detectable_effect`
  reports no difference in reach below that count. On 0/1 scores
  `compare_paired` runs the exact binomial test below 25 discordant pairs,
  and m pairs all one way give it a smallest p-value of 2 ** (1 - m). So it
  cannot reject on fewer than 6 pairs at a 5% level, 5 at 10%, 8 at 1% or 11
  at 0.1%. From 25 pairs it uses the corrected chi-square, whose smallest
  p-value at 25 pairs, about 1.6e-6, is larger than the exact test's at 24.
  Below a level of about 1.2e-7 the chi-square sets the count. Between about
  1.2e-7 and 1.6e-6 the test rejects on a few counts under 25, and then on
  none until the chi-square catches up a few counts past 25. At 1e-6 it
  rejects on 21 to 24 pairs and from 26. There `detectable_effect` calls
  fewer than 21 pairs too few for any difference, and on exactly 25 pairs at
  a discordance rate of 1, where every pair is discordant, it says the test
  rejects on no table of that size. `min_sample_size` sizes no paired eval
  below 26 there, so a difference found on 24 pairs at a rate of 1 comes
  back as 26. Connor's formula sized below these counts, where the test has
  no power at all. `min_sample_size(0.999, discordance_rate=1.0)` returned 4
  pairs on 0.6.0 and now returns 6. `min_sample_size(0.97,
  discordance_rate=1.0)` and `min_sample_size(0.95, discordance_rate=0.95)`
  returned 5 and now return 6. `detectable_effect(5, discordance_rate=1.0)`
  returned `attainable=True` and a difference of 0.969. It now returns
  `attainable=False` and NaN, and the summary says "No difference reaches
  80% power at this size. That holds at every discordance rate, since 5
  pairs are too few for any difference to reach it." The size the summary
  quotes for a 5-point difference follows the same rule. In `audit`, one
  system scored on 5 items with `discordance_rate=1.0` and an effect of 0.97
  got the info finding "This eval was large enough for the effect at issue".
  It now gets the critical "This eval had under 80% power for the effect at
  issue", which says finding the effect would take roughly 6 paired
  comparisons. If you sized a paired eval below these counts, size it again.
- **Breaking.** When the normal approximation finds no paired difference in
  reach at any rate, and the shipped McNemar test can still reject on that
  many pairs, the `detectable_effect` summary says the limit is the
  approximation's. This happens only at a level of about 5e-4 or below, on a
  count no larger than the squared critical value, such as 12 pairs at 5e-4,
  15 at 1e-4, 18 and 19 at 1e-5, and 21 to 23 at 1e-6. On 0.6.0,
  `detectable_effect(22, alpha=1e-6, discordance_rate=1.0)` printed "A
  difference can never exceed the discordance rate, which here is 100%, so
  no difference of any size reaches 80% power here." The shipped test
  rejects on 22 pairs all one way with p = 2 ** -21, and its exact power at
  a 99.9-point difference there is 0.989. The summary now says "No
  difference reaches 80% power at this size on the normal approximation,
  whatever the discordance rate. With this few pairs that approximation is
  only a rough guide, and the test evalaudit runs can reject on as few as 21
  discordant pairs at this level." On exactly 25 pairs at 1e-6 and a rate of
  1, 0.6.0 reported a difference of 99.5 points, though the test rejects on
  no table of 25 discordant pairs at that level. The summary there now says
  "No difference reaches 80% power at this size and rate. At a rate of 100%
  all 25 pairs are discordant, and at this level the test evalaudit runs
  rejects on no table of 25 discordant pairs." The `audit` power finding
  carries these sentences. An effect out of reach there gets "Even at a rate
  that allows an effect this size, the normal approximation puts no
  difference in reach of 80% power on this many pairs." in place of the
  sentence on too few pairs that the out-of-reach entry under Changed
  quotes. Text that matched the old sentences at these levels needs the new
  ones.
- **Breaking.** The paired `detectable_effect` summary gives the power of
  the shipped McNemar test where the normal approximation puts the needed
  difference above the discordance rate and the shipped test still reaches
  the power. `attainable` stays False there, since it reads the
  approximation. The shipped test has its most power at a difference equal
  to the rate, where every discordant pair goes one way, and there it can
  reach the power the approximation misses. On 0.6.0,
  `detectable_effect(220, alpha=0.01, discordance_rate=0.05)` printed
  "Reaching 80% power here would take a difference of 5.1 points. A
  difference can never exceed the discordance rate, which here is 5%, so no
  difference of any size reaches 80% power here." The shipped test has an
  exact power of 0.863 at a 5-point difference there. The summary now says
  "On the normal approximation, reaching 80% power here would take a
  difference of 5.1 points. A difference can never exceed the discordance
  rate, so on that approximation no difference of any size reaches 80% power
  at a rate of 5%. The test evalaudit runs does better than the
  approximation when nearly every discordant pair goes one way. At a
  difference equal to the rate, where every one does, its power is 86.3%. At
  any smaller difference its power is lower." There the summary no longer
  says "A null result from this eval says little about the systems.", which
  it keeps where the shipped test falls short at the rate too. With no rate
  given, the sentence on a lower rate there reads "On the approximation a
  lower rate would leave this eval out of reach too, and only a higher one
  could bring a difference in reach." The `audit` power finding carries the
  same sentences, and reads the same figure for an effect equal to the rate,
  as the next entry says. At the default 80% power and 5% level no summary
  changes this way, at rates from 0.5% to 100% on 2 to 2,000 pairs. Over
  levels from 0.2 to 1e-8, powers from 50% to 95%, rates from 2% to 100% and
  2 to 400 pairs, 358 of the 7,584 summaries that state the cap get the new
  sentences. The shipped test reaches the power in each of those 358 and in
  none of the rest. Text that matched the old sentence at those settings
  needs the new one.
- **Breaking.** The `audit` power finding agrees with the power summary it
  carries where that summary gives the shipped McNemar test's power. This
  happens on a paired design where the normal approximation puts every
  difference out of reach and the shipped test, with every discordant pair
  one way, still reaches the power at a difference equal to the discordance
  rate. An effect of interest equal to a supplied or measured rate is then
  called reached. With an assumed rate the finding is a warning instead, as
  the entry on assumed rates below says. On 0.6.0, one system scored on 220
  items with `paired=True`, `discordance_rate=0.05`, `alpha=0.01` and
  `effect_of_interest=0.05` got the critical finding "This eval had under
  80% power for the effect at issue". The shipped test has an exact power
  of 0.863 at that effect. It now gets the info finding "This eval was large
  enough for the effect at issue", and its detail says "The effect at issue
  equals the discordance rate. There every discordant pair goes one way, and
  the test evalaudit runs has the 86.3% power the summary gives." A smaller
  effect keeps the approximation's verdict under the title "On the normal
  approximation this eval had under 80% power for the effect at issue". Its
  detail says "The verdict that this eval had under 80% power is the normal
  approximation's. The test evalaudit runs has less power at the effect at
  issue than the 86.3% the summary gives at the rate, and this check does
  not work out whether it reaches 80% there." On the same eval the shipped
  test has an exact power of 0.821 at 4.9 points, which clears 80% though
  the finding stays critical, and 0.649 at 4.5 points. At the default 80%
  power and 5% level no summary gives that figure on 2 to 2,000 pairs at
  rates from 0.5% to 100%, so no finding there changes. Text that matched
  the old title at the other settings needs the new one.
- **Breaking.** On a paired design the `audit` power finding calls an eval
  large enough only where the shipped McNemar test reaches the power at the
  effect of interest, at the rate the finding reads. That power is summed
  over the tables the eval could produce. The normal approximation the sizes
  come from can run ahead of the test. One system scored on 160 items with
  `paired=True`, `discordance_rate=0.2` and `effect_of_interest=0.1` got
  "This eval was large enough for the effect at issue" on 0.6.0, and the
  shipped test has an exact power of 0.777 there. It now gets the critical
  "This eval had under 80% power for the effect at issue", whose detail says
  "On the normal approximation this eval reaches 80% power at the effect at
  issue, and the figures above are that approximation's. Summed over the
  tables this eval could produce, the test evalaudit runs has 77.7% power
  there at the supplied rate of 20%, so it falls short of 80%." It then asks
  for room above the size the summary quotes. A rate measured from the
  scores is read the same way. On 220 paired items with 38 and 28 discordant
  and an effect of 0.105, 0.6.0 gave the info finding, and the test has
  78.7% power there at the measured rate of 30%. Where the margin's interval
  rules the effect out, the finding still says so. Up to 3,000 pairs, a
  power within 1e-9 of the target is worked out again in exact arithmetic,
  with the target, the rate and the effect read as the decimals they were
  written as. There a tie reaches the target and a shortfall of any size
  does not. On the 160 items above at an effect of 0.10249462644663045 the
  test is 5e-10 short of 80%. 0.6.0 gave the info finding there. The finding
  is now critical and says the test has 79.9999999% power. Above 3,000 pairs
  the float sum decides as it stands. On about 66,000 paired settings,
  from 4 to 1,319 pairs, levels from 0.25 to 0.001 and powers from 40% to
  99%, 0.6.0 called an eval large enough where the shipped test falls short
  8,737 times at a supplied rate and 5,018 times at a measured one. 235 and
  374 of those were at the default 80% power and 5% level. Set against an
  exact enumeration of the test, this release does so nowhere on those
  settings. Text that matched the info title there needs the critical one.
- **Breaking.** With no `discordance_rate` given, the `audit` power finding
  never calls an eval large enough. The 30% it assumes is not a measurement.
  Where the normal approximation reaches the power at the effect, or the
  summary gives the shipped McNemar test's power at an effect equal to the
  rate, the finding works out the test's power at the effect at a rate of
  exactly 30%. Where that reaches the power, the finding is a warning titled
  "The power figure for the effect at issue rests on an assumed discordance
  rate". It gives that power, says the rate was assumed, and asks for the
  rate. Where it falls short, the finding is critical. One system scored on
  24 items with `paired=True` and `effect_of_interest=0.3` got "This eval
  was large enough for the effect at issue" on 0.6.0. The shipped test has
  an exact power of 0.771 there at a rate of exactly 30% and 0.746 at 31%.
  It now gets "This eval had under 80% power for the effect at issue", which
  adds "That rate was assumed. A real effect this size needs a true rate of
  at least 30%, so the assumed rate is the lowest the effect allows." On 25
  items the test has 0.807 at exactly 30%, and the finding is the warning.
  One system scored on 19 items with `paired=True`, `alpha=0.3`,
  `power=0.95` and `effect_of_interest=0.3` got
  the critical "This eval had under 95% power for the effect at issue" on
  0.6.0. It now gets the warning, which gives 95.4% at a rate of exactly 30%
  and adds "A real effect this size needs a true rate of at least 30%. At a
  higher rate some discordant pairs go the other way, and the figure no
  longer applies." The test has 0.934 there at 31%. With
  `discordance_rate=0.3` given, the same eval gets the info finding "This
  eval was large enough for the effect at issue", where 0.6.0 gave the
  critical one. On the settings in the entry above, 0.6.0 called an eval
  large enough on the assumed rate 2,453 times, and the shipped test falls
  short at exactly 30% in 1,063 of them, 27 at the default 80% power and 5%
  level. None of those settings is called large enough now. Pass the rate
  your eval produced to get a verdict on the effect.
- **Breaking.** `min_sample_size` no longer blames a rate that was never
  given. With no `discordance_rate` and a paired difference above the
  assumed 30%, `min_sample_size(0.35)` raised a `ValueError` ending "Either
  the rate is higher than the one given or the difference is not one these
  two systems can produce". It now ends "No discordance_rate was passed, so
  0.3 was assumed. A difference of 0.35 needs a rate of at least 0.35, so
  pass the rate you expect if it is that high, or lower the difference".
  With a rate passed the message is unchanged. The start of the message is
  the same, so match on that.
- **Breaking.** On an independent design at a power below a half,
  `detectable_effect` no longer misses a rise or drop that reaches the
  power when the largest change that way does not. Below a half the
  pooled test's power can rise past the target and fall back under it
  before the pass rate reaches 100% or 0%, and only the largest change was
  checked. `detectable_effect(3, baseline=0.0, power=0.1, paired=False)`
  said no difference of any size reaches 10% power, and now reports a rise
  of 38 points. 0.6.0 gave the same out-of-reach verdict there. At a power
  of a half or more nothing changes.
- **Breaking.** Below a power of a half, `audit` no longer calls an eval
  large enough for an effect whose power is under the target. It set the
  effect against the smallest difference that reaches the power, and below
  a half the differences that reach it can end before the largest
  difference the design allows. It now works out the power at the effect
  with the formula the power module sizes with. That is Connor's formula
  at the discordance rate the figure ran on for a paired design, and the
  pooled test for an independent one, on a rise when one fits and a drop
  otherwise. An effect above the discordance rate is still not reached. On
  15 paired items that all disagree, at 30% power and a level of 0.0001, the
  smallest difference is 97.4 points, and on that formula an effect of 99.95
  points has a power of 26.8%. One system scored on 15 items with
  `discordance_rate=1.0`, `paired=True`, `power=0.3` and `alpha=0.0001` got
  the info finding "This eval was large enough for the effect at issue" for
  that effect on 0.6.0, and now gets the critical "This eval had under 30%
  power for the effect at issue". Its detail adds "The effect at issue is
  larger than the smallest difference this eval could have found, and the
  eval still has under 30% power for it." At a power of a half or more this
  rule gives the verdict the smallest difference gave. On a paired design
  the finding then checks the shipped test as well, as the entry on the
  shipped McNemar test above says. On 3 items at a rate of 1 and an effect
  of 1, 0.6.0 gave a critical finding that ended "Size the next run off the
  figure above before grading anything." No figure above it was for that
  effect, and `min_sample_size` takes differences below 1, so none can be
  quoted. The finding now ends "No size is quoted, since min_sample_size
  takes differences below 1. Restate the effect below 1 and size the next
  run off it before grading anything."
- **Breaking.** `rater_agreement`, `fleiss_kappa`, `bradley_terry`,
  `position_bias` and the `human_baseline` of `judge_validation` refuse a
  frame that holds a required column twice. 0.6.0 raised errors from inside
  pandas, such as "ValueError: cannot reindex on an axis with duplicate
  labels" or "AttributeError: 'DataFrame' object has no attribute 'str'".
  Each now raises "ratings has 2 columns named 'rating'. Each required
  column must appear once, since nothing here can tell which copy to read.
  Drop or rename the extra one", naming its own frame and column.
- **Breaking.** `rater_agreement` and `fleiss_kappa` refuse an `item_id` or
  `rater_id` that cannot be a key, such as a list. 0.6.0 raised "TypeError:
  unhashable type: 'list'". It now raises "item_id must hold ids that can be
  compared and counted, such as strings or numbers, got a list in 6 of 6
  rows, the first ['a']. Convert each id to a string or a tuple first."
  Tuple ids still work.
- **Breaking.** `rater_agreement` and `fleiss_kappa` refuse an `item_id` or
  `rater_id` column that mixes strings with other types. 0.6.0 read the id 0
  and the id '0' as two items, and the rater 1 and the rater '1' as two
  raters. Take two raters who graded the same 30 items, one sheet with
  whole-number item ids and the other with the same ids as strings. On 0.6.0
  `rater_agreement` printed "Agreement was never measurable. No item was
  graded by more than one rater, so there is nothing to compare and
  Krippendorff's alpha does not exist for this data." `fleiss_kappa` raised
  "Fleiss' kappa needs at least two ratings per item", and `audit` gave the
  critical finding "Agreement was never measurable". All three now raise
  "item_id must not mix strings with other types, got '0' (str) and 0 (int).
  Convert the column to one type, so that the same id cannot end up as two
  different ones." `rater_id` gets the same message, naming `rater_id`.
  Whole numbers next to floats, such as 0 and 0.0, are still one id. Convert
  each id column to one type.
- **Breaking.** `JudgeValidation` reads every row of `by_slice` before it
  names a slice. 0.6.0 read only the first row, the lowest figure. Five
  items the judge got wrong took that row and hid a 100-item slice where the
  judge was at chance. 0.6.0 named the 5-item slice, as "Worst slice 'flip'
  agrees at -0.800 on 5 items, and its interval tops out at -0.800". With a
  20-item slice that had no interval in the first row, 0.6.0 said "No slice
  carries both an agreement figure and an interval" while two slices carried
  one, and `audit` reported "The judge tracks the humans". A slice now
  counts when its own interval ends below the lower bound on the overall
  figure. A slice whose items all carry the same two labels counts when its
  figure is under that bound. A slice with no interval for any other reason
  is passed over. The lowest slice that counts and holds 30 items or more is
  named, and a tie goes to the row that comes first. On the 5-item case the
  summary now reads "Slice 'hard' agrees at 0.005 on 100 items, and its
  interval tops out at 0.204, clear of the 0.629 lower bound on the overall
  figure. The headline number is carried by the rest of the data. Slice
  'flip' has a lower figure, -0.800 on 5 items, and was passed over because
  it holds fewer than 30 items." `audit` gives the critical finding on
  'hard'. The named slice is not always the first row of `by_slice`, so read
  `worst_slice` for it.
- **Breaking.** A slice whose items all carry the same two labels, such as
  one the humans fail on every item and the judge passes, has no interval,
  since no resample can move its figure. In `by_slice` its `ci_low` and
  `ci_high` are NaN and its `note` reads "every item carries the same two
  labels, whichever side gave which, so every resample would be the same
  data and no interval is drawn". 0.6.0 printed a zero-width interval,
  "Worst slice 'safety' agrees at -0.975 on 40 items, and its interval tops
  out at -0.975". The summary now reads "Worst slice 'safety' agrees at
  -0.975 on 40 items, below the 0.796 lower bound on the overall figure.
  Every item in it carries the same two labels, whichever side gave which,
  so no resample can move that figure and it has no interval." `audit` still
  gives the critical finding. The rule finds such a slice by its note, so no
  column or field is added. A `by_slice` built by hand with no `note` column
  still works, and then no slice counts as fixed. A missing note reads as no
  note. Test the bounds for NaN before reading them, and read `note` for the
  reason.
- **Breaking.** `judge_validation` with a `human_baseline` refuses ids that
  mix strings with other types, in the baseline's `item_id`, `cluster_id`
  and `rater_id` columns and in `item_ids`. 0.6.0 read rater 7 in one file
  and rater '7' in another as two raters. With the same ratings they agreed
  perfectly, and the human-human alpha of 1.000 made the judge look worse
  than a second human. It now raises "human_baseline rater_id must not mix
  strings with other types, got '7' (str) and 7 (int). Convert the column to
  one type, so that the same id cannot end up as two different ones."
  `item_ids` gets the same message, naming `item_ids`. Whole numbers next to
  floats, such as 0 and 0.0, are still one id. Convert each id column to one
  type before the call, for example with `astype(str)`.
- The cluster bootstrap behind `human_baseline` draws its resamples in
  blocks, as the other bootstraps do. 0.6.0 drew every resample at once,
  about 31 bytes for each cluster and resample. Under tracemalloc, 4,000
  single-item clusters with `n_boot=4000` peaked at 490 MB, and 16,000
  clusters with the default 1,000 resamples peaked at 496 MB. Those calls
  now peak at 41 MB and 48 MB, against 39 MB and 40 MB for the same calls
  without a baseline. The blocks come from the same random stream, so the
  intervals are the same numbers as before. On five seeded designs every
  bound matched 0.6.0 exactly.
- Messages from `bradley_terry`, `position_bias`, `judge_validation`,
  `length_bias` and `rater_agreement` print the values they quote as plain
  Python. An id or a name read out of a frame is a numpy scalar, and 0.6.0
  printed "item np.int64(0) names 'b'", and "np.str_('B')" for a name held
  as a numpy string. It now prints "item 0 names 'b', which is neither 'B'
  nor 'C'". The refusals for labels, ratings and ids that mix strings with
  other types do the same, in those functions and in `cohens_kappa` and
  `fleiss_kappa`. A string held in a 0-d array or given as a numpy string
  prints as 'a' (str), as a plain string does, and a numpy integer as 1
  (int). A numpy float keeps its type name, as in 0.1 (float32), since the
  type a number was stored in decides how it is read.
- **Breaking.** A figure that would take more than 20 decimal places prints
  in scientific notation, with two significant figures. It never prints a
  nonzero value as zero. `score_ci([1e-300, 2e-300, 3e-300])` printed
  "Mean score 0.000 (95% CI: 0.000-0.000, n=3)" on 0.6.0 and now prints
  "Mean score 2e-300 (95% CI: 1e-300 to 3e-300, n=3)". A rate of 5e-324 in
  a power summary printed "0." and 321 zeros before "49%", and now prints
  "4.9e-322%". A figure of 8.3e-17 still prints as 0.000000000000000083.
- **Breaking.** A `baseline` of -0.0 in `detectable_effect` and
  `min_sample_size` is read as 0. The summary said "from a -0% baseline" and
  now says "from a 0% baseline", and the result's `baseline` is 0.0.
- **Breaking.** Where the smallest difference a power summary reports and
  the difference it is set against print as one figure at one decimal place
  without being equal, both now print to the place where they part. In
  `detectable_effect` that other difference is the 5-point reference, and in
  the `audit` power finding it is the effect at issue. On 0.6.0
  `detectable_effect(930).summary()` said "the smallest difference it could
  have found is 5 points" and then "To find a 5-point difference you would
  have needed roughly 940 comparisons, and this eval ran 930." It now says
  "5.03 points". One system scored on 94 items with `paired=True`,
  `discordance_rate=0.1` and `effect_of_interest=0.09` gets the critical
  finding on both releases. 0.6.0 printed "The effect at issue is 9.0
  points" there beside a smallest difference of "9 points". It now prints
  "The effect at issue is 9 points" beside "9.02 points". Figures that part
  at one decimal place print as before, such as 10.3 points at 220 pairs.
- **Breaking.** `bradley_terry` on boards of 258 or more models could call a
  connected board disconnected. Its reachability check counted paths in 8
  bits, so a count of 256 read as no path. A 258-model board where two hub
  models each played all 256 others returned `connected=False` with no
  ratings. It now fits, and the check runs faster. Boards of 257 models or
  fewer get the same answer as before.
- **Breaking.** `bradley_terry` checks that its fit converged. 0.6.0 stopped
  after its step limit and returned the last step with no flag. A fit that
  has not settled is now refused, with the new field `converged` False, and
  resamples that do not settle are set aside and counted in
  `n_boot_unconverged`. A resample whose Newton step cannot be solved is
  counted there too. On five seeded designs the ratings moved from 0.6.0 by
  at most 4e-16 and the bounds by at most 9e-16. On 480 random boards both
  moved by at most 8e-12. Check `converged` before reading the ratings.
- **Breaking.** `bradley_terry` names every model that never lost. With a
  and b each unbeaten in separate groups, `undefeated` was `('a',)` and the
  summary named only a. It is now `('a', 'b')` and the summary says "a and
  b each never lost a comparison". `winless` works the same way, and the new
  `undefeated_groups` and `winless_groups` fields keep the groups apart.
- **Breaking.** `bradley_terry` refuses model names of mixed types and
  missing names with a `ValueError`. Names 1 and "b" raised "TypeError: '<'
  not supported between instances of 'str' and 'int'" and now raise "model
  names must all be text or all be numbers", suggesting `.astype(str)`.
  `True` and `1` used to merge, and are now refused. `n_boot=True` and
  float counts are refused. `to_elo` refuses a scale that is not a finite
  positive number, and a base that is not finite.
- **Breaking.** `bradley_terry` and `to_elo` read a gap of at most 1e-9
  log-odds as zero, the tolerance the fit stops at. On a balanced board many
  resamples tie two models exactly, and the fit returned the tie as a few
  1e-17, which counted as above zero. Four equally strong models on 12
  items, every pair judged once per item, gave d against b a lower bound of
  5.551115e-17 and called the pair separable. That bound is now 0 and the
  pair is not separable. Over 40 such boards, 11 pairs had a bound within
  1e-9 of zero and 5 of them were called separable. None are now.
- **Breaking.** `bradley_terry` no longer raises a raw
  `numpy.linalg.LinAlgError` on a lopsided board whose maximum exists. Five
  models with 406 comparisons and wins `[[0, 1, 0, 0, 2], [0, 0, 2, 100, 0],
  [100, 100, 0, 0, 0], [0, 0, 0, 0, 1], [100, 0, 0, 0, 0]]` fitted with
  `n_boot=0`, but at the default `n_boot` raised "Singular matrix" on 20 of
  20 seeds, and the ratings were lost with it. The fit now shortens a Newton
  step that would move a gap by a lot, and a resample whose step cannot be
  solved is counted in `n_boot_unconverged`. That board returns its five
  ratings, the same as an independent BFGS fit to 5e-10, and no interval,
  since most resamples leave a model unbeaten.
- **Breaking.** `bradley_terry` refuses an `item_id` column that mixes text
  with other types, with "item_id must not mix strings with other types, got
  '0' (str) and 0 (int). Convert the column to one type, so that the same id
  cannot end up as two different ones." Two files of the same 60 prompts,
  one read with whole-number ids and one with text ids, counted as 120
  items. At 36 wins of 60 the gap interval was 0.067 to 0.808 and the pair
  separable. Read with one type of id it is -0.067 to 1.012 and not
  separable. Missing item ids are not a second type and are handled as
  before. `to_elo` refuses the same column through `bradley_terry`.
- **Breaking.** `bradley_terry` still reads a missing winner as a tie, and
  now says so. With 3 blank winners among 30 comparisons, the summary adds
  "3 rows had no winner recorded and were counted as ties. If a blank means
  the judgement was never made, drop those rows before fitting." after the
  opening sentence. The count is in `n_missing_winners`.
- **Breaking.** `bradley_terry` and `to_elo` with `n_boot=1` give the real
  reason there is no interval. On five wins, one loss and four ties, 0.6.0
  printed "No interval: 0 of 1 resample came back undefined, above the 10%
  this reports through", though the one resample was usable. A percentile
  interval needs at least two resamples. It now prints "There is no
  interval. 1 of 1 resample came back usable, and a percentile interval
  needs at least two. Run this again with more resamples, such as 1000.
  Without an interval no pair can be called separable." Use 1000 or more
  resamples.
- `bradley_terry` and `position_bias` accept categorical columns and the
  nullable columns that `convert_dtypes()` makes, with a missing winner as
  `pd.NA`. 0.6.0 raised "TypeError: Categoricals can only be compared if
  'categories' are the same." or "TypeError: float() argument must be a
  string or a real number, not 'NAType'". They now give the same result as
  a plain frame. `audit` reads its `comparisons` frame the same way.
- **Breaking.** `audit` no longer reports a margin it could not test as
  clearing zero. `audit(scores={"new": [0.9], "old": [0.1]},
  config={"seed": 0})` gave an info finding titled "The headline margin
  clears zero", and 0.6.0 printed the summary "No critical findings and no
  warnings. The 2 checks that ran did not find a problem in what they could
  test. That does not mean the eval is sound. 5 checks could not run for
  lack of data. They are listed at the end." It now gives a critical
  finding titled "The headline margin cannot be tested on this data", a
  warning for each score with no interval, and the summary "1 critical
  finding, 2 warnings and 0 for context. On the critical finding this data
  cannot support the conclusion as stated. That does not mean the
  conclusion is wrong. 2 checks had data and could not give an answer.
  Their findings say why. The pairing of the two systems was inferred from
  equal length, and the margin finding says how to confirm or override it.
  4 checks could not run for lack of data and 1 check had data it could not
  use. They are listed at the end." The finding is a warning when the claim
  asserts no direction. The finding quotes the refusal from the compare
  function with the system names where the message says a and b, as in "new
  and old must hold at least 6 paired items for a bootstrap interval at 95%,
  got 1.", and its action points back at the fix the refusal gives instead
  of repeating "Score more items". The summary's opening for a check that
  had data it could not use is described under Changed.
- **Breaking.** `audit` no longer passes rater or judge agreement on its
  interval when that interval has no width. On five items that two raters
  graded the same,
  0.6.0 gave an info finding titled "Rater agreement holds up" with
  "Krippendorff's alpha 1.000 (95% CI: 1.000 to 1.000, ...)" and "Nothing
  to do here." The interval measured no sampling error, and five items
  cannot show agreement above 0.800. At the nominal level, a record with
  no disagreement on any item is now read on a lower bound on alpha in
  place of the interval. The bound takes the exact one-sided
  Clopper-Pearson upper bound on the share of items that disagree, and
  assumes every rating on each such item is a different label, so a label
  never seen on the agreeing items is covered. It also assumes those items
  carry no more ratings than the most any item in the data carries, which
  a design that sends only contested items to extra raters breaks. With a
  third rater giving a third label on each contested item, a perfect
  record passed a population whose alpha sat 0.001 below the line on up to
  6.4% of samples at 95% and a line of 0.667, and on up to 10.3% at 0.9.
  It passes when that bound clears the threshold, and `Finding.lower_bound`
  holds it. On 100 items that two raters graded the same, half of them 1,
  the bound is 0.941. The finding keeps the 0.6.0 title "Rater agreement
  holds up", and its lead says "The one-sided 95% Clopper-Pearson upper
  bound on the share of items with any disagreement is 3.0%." and that
  alpha "would still be 0.941". It then says "The bound assumes an item
  where the raters disagree carries at most 2 ratings, the most any item
  here carries, which does not hold if contested items were sent to extra
  raters." On the five items the bound is 0.155. That finding is a
  warning titled
  "Rater agreement is perfect on 5 items, and its interval has no width",
  counted as unanswered. It says "The exact 95% Clopper-Pearson upper bound
  on the share of items with any disagreement is 52.2%", and asks for more
  items graded twice. The judge check reads "Judge-human agreement is
  perfect on 6 items, and its interval has no width" in the same case.
  When too many resamples were undefined for an interval, a perfect rater
  record whose bound falls short gets the unanswered warning "The data cannot
  show that rater agreement clears the working threshold", which quotes no
  bound. At the ordinal and interval levels no bound is read, since the
  values a perfect record shows need not span the scale. Every perfect
  record there is one of these two unanswered warnings. The no-width one
  covers 200 items rated 1 to 5 that two raters graded the same, which
  0.6.0 passed. The reading is not monotone in the evidence in four known
  cases. At those two levels the same items with one mild disagreement,
  such as a 1 against a 2, can still pass on their interval. One extra
  rating on a single item, even one that agrees, can weaken the bound,
  since the bound reads the most ratings on any item over the fewest. On
  40 alternating items graded by two raters, a third rater who agrees on
  one item takes the bound from 0.857 to 0.786, and a line of 0.8 that
  the record passed is left unanswered. With three or more ratings per
  item, one disagreement can pass where the perfect record does not, since
  a split that uses fewer labels than ratings, such as two against one,
  adds less than the bound allows for. With three or four raters this
  shows at the default settings. On 15 items graded by three raters, 7 of
  them 1, the bound is 0.644, and the same items with one item split two
  against one pass on an interval from 0.707 with `seed=0`. With two
  ratings per item, one disagreement can read stronger than none,
  because the bootstrap at one disagreement can be tighter than the exact
  bound. This is more likely at a high confidence such as 99% than at
  95%, with fewer resamples, and when the disagreement uses a label no
  agreeing item uses. On 18 items graded by two raters, the first 6 of
  them 1, the bound is 0.665, short of 0.667, and with `n_boot=40` and
  `seed=3` the same items with the last one split pass on an interval
  from 0.751. With `n_boot=0` no bound is read. An
  interval whose ends match below 1.000, at or above the threshold, gets a
  title that says agreement is constant across resamples. One whose ends
  match below the threshold keeps its 0.6.0 title, such as "Judge-human
  agreement is below the working threshold", and counts as answered. For a
  judge that inverted every label on 40 items, 0.6.0 printed "(95% CI:
  -0.975 to -0.975, ...)". The lead now says "Every resample of these items
  gives the same alpha, so there is no sampling error to place against the
  line, and the value itself sits below it." and gives the exact upper
  bound on the share of items where the judge gives the human label, 8.8%
  for 0 of 40. The module summary carried in the finding says the alpha
  sits below 0.667 as well, so nothing in the finding says the judge may
  not fall short of the line.
- **Breaking.** An agreement or judge finding says once that the grades
  or the judge may not fall short of the line. When the interval runs both
  sides of 0.667, the module summary in the detail says "That does not
  mean it falls short of it.", and 0.6.0 said it again in the action, as
  "That does not mean they fall short of it." for the raters and "That
  does not mean it falls short of it." for the judge. The action now
  leaves it out when the summary carries it, and keeps it when the
  summary does not.
- **Breaking.** `audit` validates its config before any check runs. 0.6.0
  accepted `power=0.04` with `alpha=0.05`, a threshold of NaN, 1.5 or
  "0.7", an effect of 1.5 or infinity, a discordance rate of 0, `paired`
  set to "yes", and a discordance rate with `paired=False`. Each now raises
  a `ValueError` that names the value and says what to pass. Some of these
  were accepted only because the check that used them did not run, so a
  config that worked on 0.6.0 can raise now. Fix the value it names. A
  NaN threshold is told "NaN is not a number, so it sets no line to hold
  alpha to." Minus infinity is told "As a float it is minus infinity, so it
  sets no line to hold alpha to." A threshold above 1 is told "Alpha cannot
  exceed 1, so a line above it can never be cleared." A `confidence`,
  `power` or `alpha` that is not a number, such as the string "0.95", raised
  "TypeError: '<' not supported between instances of 'int' and 'str'".
  `confidence` goes through the check every module runs, so
  `confidence="0.95"` now raises "confidence must be in (0, 1), got '0.95',
  which is not a number. Pass the level as a number, such as 0.95", as
  `score_ci` does. `power="0.8"` raises "power must be a number in (0, 1),
  got '0.8' (str). Pass it as a number, such as 0.8". `confidence`,
  `power` and `alpha` are read the way the modules read a level, and the
  report's config holds the plain float read. A float32 or float16 is the
  decimal its own type prints, so `alpha=np.float32(0.05)` is 0.05 and
  adds no note that the interval and the power figure are at different
  levels. A Decimal, a Fraction or a float64 is the nearest float.
  `confidence=Decimal("0.95")` raised "TypeError: ufunc 'ndtri' not
  supported for the input types" on 0.6.0 and now gives the same report
  as 0.95.
- **Breaking.** `audit` reads `agreement_threshold`, `judge_threshold`,
  `effect_of_interest` and `discordance_rate` the way it reads `confidence`,
  `power` and `alpha`, and the report's config holds the plain float.
  `agreement_threshold=np.float32(0.667)` is the 0.667 line. 0.6.0 kept the
  float32, which is 0.6669999957084656. `judge_threshold=Decimal("0.7")` is
  0.7, and a NumPy integer or a Fraction is its float. A threshold that is
  not a number raises "judge_threshold must be a finite number no greater
  than 1, got '0.7'. Its type is str. Pass the line as a number, such as
  0.667". An effect or rate that is not a number gets "Its type is str, so
  pass it as a number." after the value it names. Pass these as numbers.
- **Breaking.** `audit` names unknown config keys of mixed types.
  `config={1: 2, "zz": 3}` raised "TypeError: '<' not supported between
  instances of 'str' and 'int'" while sorting the keys. It now raises the
  `ValueError` "unknown config keys [1, 'zz']." followed by the valid keys,
  as for any unknown key. Catch `ValueError` there.
- **Breaking.** `audit` refuses an `n_boot` that leaves less than one
  resample in each tail of the interval, before anything runs. The floor
  is 2 / (1 - confidence) rounded up, so 20 at 90%, 40 at 95% and 2000 at
  99.9%. `n_boot=2` ran on 0.6.0 and now raises "n_boot must be 0 for no
  interval or at least 40 at 95% confidence, got 2. Fewer leave less than
  one resample in each tail, so each bound is the most extreme resample
  drawn. Use 1000 or more for anything you report". A confidence of 0.999
  with the default `n_boot` of 1000 ran on 0.6.0 and now raises "n_boot
  must be 0 for no interval or at least 2000 at 99.9% confidence, got
  1000." Pass an `n_boot` of at least the floor, or 0 for no interval. A
  negative count raised "n_boot must not be negative, got -1" in `audit`
  and `bradley_terry`. Both now raise "n_boot must be 0 for no interval or
  a positive whole number, got -1. Pass 0 to skip the interval, or a
  resample count such as 1000".
- **Breaking.** `audit` checks `seed`, `claims_direction` and `claim`
  before any check runs. On 0.6.0, `seed=-1` raised numpy's "ValueError:
  expected non-negative integer", `seed=1.5` raised a numpy `TypeError`,
  `seed=True` passed, and `seed="x"` passed on 0/1 scores and raised on
  ratings, so whether a bad seed raised depended on the data. Each now
  raises "seed must be None or a non-negative whole number, got -1. Pass an
  int such as 0 for results that reproduce, or None for fresh resamples
  on every run", whatever the data. That is the check and the message
  every module gives, so a numpy integer prints as the number it holds,
  and `np.int64(-2)` prints as -2. `claims_direction="no"` was read as
  True and turned a warning into a critical finding. It now raises
  "claims_direction must be True or
  False, got 'no'. Set it to False when nothing claims that one system beat
  the other". A `claim` that is not a string, such as 123, is refused too.
  A numpy integer is accepted as a seed, and `np.bool_` as
  `claims_direction`. A numpy `Generator`, `SeedSequence` or
  `BitGenerator` seed ran on 0.6.0 and is now refused before the shared
  check, as in "seed must be None or a non-negative whole number, got a
  numpy Generator. The audit keeps its seed in the config so the report
  can be run again from it, and a numpy seed object cannot be passed back
  in that way. Pass an int such as 0 for a report that reproduces, or None
  for fresh resamples on every run". Pass an int. The module functions
  still take a `Generator`, a `SeedSequence` or a `BitGenerator`.
- **Breaking.** `audit` refuses two pandas Series whose indexes hold a
  shared label at different positions when it would pair them, that is
  with `paired=True`, or with `paired=None` and equal lengths. It pairs
  items by position and does not align them on the index, so on 0.6.0 a
  shuffled Series paired different items with each other with no notice.
  On 300 paired 0/1 items indexed q0 to q299, lined up the interval runs
  from 11.6% to 26.2% with 135 changed items. With old shuffled, 0.6.0
  printed "Difference 19.0% (95% CI: 11.1% to 26.6%, paired, n=300). ...
  151 of 300 items changed between systems." It now raises "scores for new
  and old must be in the same item order for a paired comparison, got two
  pandas Series whose indexes hold the same labels in a different order."
  When the indexes share only some labels, the message says they "share
  labels but hold them at different positions". The message names the
  first mismatch and says to reindex one Series on the other's index,
  keeping only the items both hold, or to set `paired=False`. The judge
  inputs are checked the same way, as described below for
  `judge_validation`. The `audit` docstring now says it pairs by position.
- **Breaking.** `audit` points to `bradley_terry` when it is given a
  `bradley_terry` frame as `comparisons`. 0.6.0 raised "comparisons is
  missing required column(s): pair_id, option_a, option_b. ..." It now
  raises "comparisons must be the position-bias frame, with pair_id,
  option_a, option_b and winner columns, got columns item_id, model_a,
  model_b and winner. That is the frame bradley_terry takes." and says to
  call `bradley_terry` on the frame for a leaderboard.
- **Breaking.** The summary of an empty `AuditReport` read "No check could
  run, so this report has tested nothing. Every check ran." It now reads
  "This report holds no findings and lists no check that could not run, so
  it has tested nothing."
- **Breaking.** `compare_paired` refuses two pandas Series whose indexes
  hold the same labels in a different order. It pairs items by position, so
  such Series paired different items with each other. With 300 0/1 scores
  indexed q0 to q299 and the second Series shuffled, 0.6.0 printed
  "Difference 1.0% (95% CI: -7.0% to 9.0%, paired, n=300). ... 149 of 300
  items changed between systems." Lined up, the same data gives -6.0% to
  8.0% and 115 changed items. The call now raises "a and b must list the
  items in the same order, got two pandas Series whose indexes hold the
  same labels in a different order." The message names the first
  mismatched position and its two labels. Pass `b.reindex(a.index)`, or
  sort both with `sort_index()`. Series whose indexes share only some
  labels, at different positions, are refused too. With the second Series
  shuffled and one of its labels renamed, 0.6.0 printed "Difference 3.5% (95%
  CI: -6.6% to 13.5%, paired, n=200). ... 105 of 200 items changed between
  systems." The call now raises "... got two pandas Series whose indexes
  share labels but hold them at different positions." and suggests
  `shared = a.index.intersection(b.index)`, then `a.loc[shared]` and
  `b.loc[shared]`, or `.to_numpy()` when the index is not an item id.
  Arrays, lists, a Series beside a list, and Series whose indexes match or
  share no label pair by position as before.
- **Breaking.** `judge_validation`, `cohens_kappa` and `length_bias` refuse
  two pandas objects they would pair whose indexes hold a shared label at
  different positions. The check runs on every pair of pandas Series and
  frames, so a list among them does not stop it. That covers each pair
  among `human`, `judge` and `slices`, and with a `human_baseline`,
  `item_ids` with each of those three. It also covers `r1` and `r2`,
  `preferences` and `lengths`, `preferences` and `human_preferences`, and
  `lengths` and `human_preferences`. With the judge labels on 200 items shuffled,
  0.6.0 `judge_validation` paired them with the wrong items and printed
  "Judge and human agree at alpha -0.060 (95% CI: -0.200 to 0.076, nominal,
  200 items)." It now raises "human and judge must list the items in the
  same order, got two pandas Series whose indexes hold the same labels in a
  different order." and suggests `judge.reindex(human.index)` or
  `sort_index()`. With `human` as a list, `judge` a Series keyed by item id
  and `slices` the same ids shuffled, 0.6.0 put math at 40% accuracy and
  code at 60% in `by_slice`, where lined up the judge got every math item
  right and every code item wrong. It now raises "judge and slices must
  list the items in the same order, ...". `audit` raises the same for its
  judge inputs, where 0.6.0 gave a warning titled "Judge-human agreement is
  below the working threshold", and in place of a critical finding titled
  "The judge comes apart on one slice of the data". With a human baseline
  on 60 items and `item_ids` taken from a copy of the frame in another
  order, 0.6.0 paired each judge label with another item's human ratings.
  It put the judge-human alpha at 0.319 against 0.702 between the humans,
  and said "the judge agrees with a human less than a second human does".
  Lined up, the judge-human alpha is 0.751, and the interval on the
  difference includes zero. It now raises "human and item_ids must list
  the items in the same order, ..." and suggests
  `item_ids.reindex(human.index)`. `item_ids` given as a pandas Index,
  such as the index of that copy, holds the ids as its labels, so its
  values are compared with the index of each label input that is a Series.
  0.6.0 gave the same 0.319 for it, and it now raises "human and item_ids
  must list the items in the same order, got a pandas Series and a pandas
  Index, and the index of human holds the same labels as item_ids in a
  different order." and suggests passing `human.index` as the ids. The
  index pandas gives a Series built without one, a RangeIndex from 0 in
  steps of 1 with no name, numbers the positions and names no item, so an
  Index of ids is not compared with it and pairs by position as a list
  does. With ids 1 to 60 in a column of a frame with that index,
  `item_ids=pd.Index(frame["item_id"])` beside `frame["human"]` gives the
  judge-human alpha 0.751 against 0.702, as on 0.6.0. An unnamed integer
  index equal to that one, such as the one `sort_index()` leaves, is read
  the same way. A RangeIndex with a name, such as the one
  `set_index("item_id")` makes from ids 0 to 59, holds labels and is
  compared. The row numbers of a sorted or filtered frame cannot be told
  from integer ids. Where they share labels with an Index of ids at other
  positions the call is refused, although 0.6.0 read it correctly when the
  rows lined up. The message says the index may hold row numbers, and that
  the ids then go in as a list with `list(item_ids)`. A pandas Index given
  as labels, picks or scores holds those values themselves, which say nothing about which
  item sits where, so it pairs by position, as a list does. A missing
  value inside a MultiIndex label counts as the same label on both sides,
  as a missing label does, so a reversed MultiIndex holding NaN is
  described as the same labels in a different order, in every function
  that runs this check.
- **Breaking.** A ratings frame whose every rating is missing raised
  "ratings must not be empty" in `rater_agreement` and `fleiss_kappa`, which
  reads as a frame with no rows. It now raises `InsufficientDataError`,
  "ratings must hold at least one rating, got 4 rows and every rating is
  missing (None, NaN or pd.NA)", with the rule and what to check. A frame
  with no rows keeps the old message and a plain `ValueError`.
  `judge_validation` with no item labelled by both sides raised a plain
  `ValueError`, "no item carries a label from both sides", and now raises
  `InsufficientDataError` with the same message. `audit` raised on such
  judge data on 0.6.0. It now reports the check as unanswered, titled
  "Judge-human agreement could not be measured on this data", and keeps
  the other findings. `except ValueError` still catches both. A check of
  `type(e) is ValueError` no longer matches.
- **Breaking.** `judge_validation` reads a NaN of any float width, such as a
  float32 NaN, as a missing label. 0.6.0 counted a float32 NaN as a label.
  On 10 items with one missing label, 0.6.0 gave alpha 0.4673 on 10 items
  with none dropped in float32, and 0.575 on 9 items with 1 dropped in
  float64. Both now give 0.575 on 9 items.
- **Breaking.** At the ordinal and interval levels, `rater_agreement` and
  `judge_validation` read ratings given as plain floats, float64, integers
  or numeric strings within 4 units in the last place of the largest rating
  as one value, the rule `score_ci` uses for float64 scores, so 0.1 + 0.2
  and 0.3 are one rating. Float32 and float16 ratings are read as stored, as
  the next entry says. On 40 items whose ratings matched apart from that
  rounding, 0.6.0 printed "Krippendorff's alpha -0.039 (95% CI: -0.097 to
  0.000, ordinal, 40 of 40 items graded more than once)." Alpha is now
  undefined, and the summary says every rating that could be compared was
  identical. `judge_validation` counts accuracy matches the same way at
  those levels. The nominal level still compares labels as given.
- **Breaking.** `rater_agreement`, `cohens_kappa`, `fleiss_kappa`,
  `judge_validation` and the rater and judge checks in `audit` read float32
  and float16 ratings and labels as stored, at every level, and tell them
  apart by the rules an earlier entry gives for scores. Equal float32 or
  float16 values are one label, and different ones are two. A float32 0.7
  and a float64 0.7 are one label, since the float64 0.7 stored as float32
  is the float32 0.7. 0.6.0 widened the float32 to 0.69999999 and counted
  two labels. On 60 items with human labels in tenths stored as float32 and
  judge labels in float64, 0.6.0 printed "Judge and human agree at alpha
  0.021 (95% CI: -0.062 to 0.084, nominal, 60 items). Plain accuracy is
  10.0%." The same labels in float64 print "Judge and human agree at alpha
  0.611 (95% CI: 0.459 to 0.743, nominal, 60 items). Plain accuracy is
  66.7%." The float32 labels now print that too, whether they come as an
  array, a Series, a list of numpy values, 0-d arrays, an `array.array("f")`
  or a `memoryview`. Their ordinal alpha was 0.546 and is now 0.607, as in
  float64. `cohens_kappa` on the same two lists gave 0.079 and now gives
  0.609. In a ratings frame whose rating column holds the values as objects,
  `fleiss_kappa` gave 0.013 and now gives 0.608. The judge check in `audit`
  gave the warning "Judge-human agreement is below the working threshold"
  and now gives the float64 finding, "The data cannot show that the judge
  clears the working threshold". A float32 `human_baseline` is read the same
  way, from a float32 column or from 0-d arrays. On a baseline of two
  raters' tenths on 40 items, stored as float32, the judge-human alpha was
  0.195 on 0.6.0 and is now 0.596, the float64 figure. Two float64 labels
  that both store as one float32 label are one label too when that float32
  label is among the labels compared, such as 0.1 and 0.10000000149011612
  beside a float32 0.1. Without it they are two. `rater_agreement` looks
  for it among the ratings on items graded more than once, and each slice
  of `judge_validation` looks within the slice.
- At the interval level, distances are taken between the stored ratings.
  Float32 or float16 ratings can then give an alpha a little away from the
  one their decimals give in float64. Two raters' tenths from 69.9 to 71.1
  on 60 items, stored as float16, give interval alpha 0.931 in
  `rater_agreement` and in `audit`, as on 0.6.0. The same tenths in float64
  give 0.942. The ordinal alpha is 0.944 for both. Float16 tenths from 0 to
  100 keep every distinct rating, and alpha on them equals Krippendorff's
  alpha on the stored values. Pass ratings in float64 when the interval
  alpha must match their decimals.
- **Breaking.** `rater_agreement` and `judge_validation` report an alpha
  within 1.4e-14 of zero as 0, for the estimate and for each resample, since
  that much is rounding in its arithmetic. Take 40 items rated 0.7 by two
  raters, with one rating of 0.70000005, all in float64. At the interval
  level 0.6.0 printed "Krippendorff's alpha 1.386", above the most alpha can
  be. The exact value is 0, and that is what it now gives at every level.
- **Breaking.** Interval-level alpha no longer depends on the unit. Ratings
  scaled by 1e-200 or by 1e200 printed "Krippendorff's alpha is undefined"
  on 0.6.0, with overflow warnings, where the same ratings at their own
  scale gave 0.867. Both now print "Krippendorff's alpha 0.867 (95% CI:
  0.786 to 0.912, interval, ...)", as at the original scale.
- `rater_agreement` and `judge_validation` at the ordinal and interval
  levels no longer build tables of items by distinct grades, or of items by
  grades squared at the ordinal level, so memory stays flat as grades get
  finer. 1,500 items graded by two raters with 2,465 distinct two-decimal
  grades at `level="ordinal"` raised "MemoryError: Unable to allocate 67.9
  GiB for an array with shape (1500, 2465, 2465)", and `audit` lost every
  other finding with it. It now runs in about a second with a peak of 21
  MiB, and the audit answers every check. At the interval level 4,000 items
  with 4,113 distinct grades peaked at 346 MiB and now peak at 28 MiB.
  Alpha, its interval and both tables are the same to within 6e-16, from the
  same seed.
  At the nominal level `audit` reads its bound for a record with no
  disagreement from the ratings each item holds, without a table of items by
  labels. Two raters who agree on 4,000 items with 3,933 distinct
  three-decimal labels at `level="nominal"` peaked at 242 MiB in
  `rater_agreement` and in `audit` on 0.6.0, and both now peak at 24 MiB.
- **Breaking.** `rater_agreement` lists items that disagree by exactly the
  same amount in the order they first appear. At the nominal level an item
  graded a, b, b and one graded a, b, b, c, c, c, c both disagree on two
  thirds of their pairs. 0.6.0 listed the second first, at
  0.6666666666666667 against 0.6666666666666666. Both now read
  0.6666666666666666 and keep their order. This is exact for labels, ranks
  and whole or half grades. A decimal grade such as 0.1 has no exact binary
  form, so two items on such grades can still differ in the last digit.
- `rater_agreement` and `fleiss_kappa` read a rating held in a 0-d array,
  such as `np.array("good")`, as the value it holds, as `cohens_kappa` and
  `judge_validation` already did. 0.6.0 raised "TypeError: unhashable type:
  'numpy.ndarray'" on text held that way. A rating that cannot be a label,
  such as a list, is refused with "rating must hold ratings that can be
  compared and counted, such as strings or numbers, got a list in 8 of 8
  rows, the first [1]. Convert each rating to a string or a tuple first."
  0.6.0 raised "TypeError: unhashable type: 'list'".
- **Breaking.** `judge_validation` refuses labels given as one value, the
  way the score functions refuse one score. `judge_validation("xyxy",
  "xyyy")` read each string as four one-character labels and printed "Judge
  and human agree at alpha 0.533 (95% CI: -0.400 to 1.000, nominal, 4
  items)." It now raises "human must be one-dimensional, one label per
  item, got a single value of type str. Pass a list or array with one label
  for each item". Bytes are refused the same way, where `b"xy"` was read as
  the numbers 120 and 121. So are a bytearray and a memoryview, which 0.6.0
  read as byte values too. `cohens_kappa(bytearray(b"abcabcabca"),
  bytearray(b"abdabcabca"))` gave "Cohen's kappa 0.855 (10 items, 2 raters,
  4 categories)". A single number raised "TypeError: 'int' object
  is not iterable" and now raises the same `ValueError`. If each character
  is a label, pass `list("xyxy")`. The same rule covers `human`, `judge`,
  `slices` and `item_ids` in `judge_validation`, `r1` and `r2` in
  `cohens_kappa`, and `preferences` and `human_preferences` in
  `length_bias`. A dict, a DataFrame, a set, a 0-d array and an array with
  more than one dimension are refused as well. `cohens_kappa` on two dicts
  scored their keys and gave kappa 1.0. It now raises "r1 must be
  one-dimensional, one label per item, got a dict. Python reads a mapping
  as its keys, which are not the labels. Pass the labels in item order, as
  a list or as pd.Series(mapping)". `cohens_kappa("abc", "abd")` read three
  one-letter labels and gave kappa 0.571, and now raises the single-value
  message. Pass a list, a one-dimensional array or a Series in item order,
  `pd.Series(mapping)` for a dict, or `df["col"]` for one column of a
  frame. A tuple inside the list is one label, and a generator is read
  once. A label held in a 0-d array is the value it holds, as in
  `judge_validation` and `cohens_kappa` on 0.6.0. `length_bias` raised
  "TypeError: unhashable type: 'numpy.ndarray'" on such picks on 0.6.0 and
  now reads them the same way. A numpy record, a value with named fields,
  is refused as a label. A label that is a record, bare or held in a 0-d
  array, masked or not, now raises "human must be one-dimensional, one
  label per item, got a numpy record with fields 'a' and 'b' at position
  0. Give each item one label". An array of records, masked or not, raises
  "... got an array of records with fields 'a' and 'b'. Pass the one field
  that holds the labels, such as human['a']". A record type with one field
  is described as "with the field 'a'", and one with no fields, such as
  `np.dtype([])`, as "with no fields". The `audit` judge check gives the
  same refusals. Some of these calls gave a result on 0.6.0. `cohens_kappa`
  read two arrays of records as one category per distinct record. Records
  holding the labels in one field and 0.0 in the other gave "Cohen's kappa
  0.583 (10 items, 2 raters, 2 categories)", the kappa of those labels,
  from plain, read-only and `np.rec` arrays, from masked arrays, whose
  mask it did not read, and from records with one field. Two arrays of
  records with no fields gave
  "Cohen's kappa is undefined". `judge_validation` gave alpha 0.604, the
  alpha of the labels, on two read-only record arrays with two fields.
  With one field it gave 0.604 on two plain, two read-only and two
  `np.rec` arrays, and masked ones raised a `TypeError`. On two read-only
  record arrays with no fields it gave "Judge and human agreement is
  undefined (nominal, 10 items)". The `audit` judge check ran on each pair
  that gave a result in `judge_validation`.
  Each of these calls is now refused. Records beside plain labels, records
  inside the labels and the other arrays of records raised a `TypeError`
  from numpy or pandas on 0.6.0, such as "unhashable type: 'writeable
  void-scalar'". `length_bias` refused read-only record picks with
  "preferences must take exactly two values" and raised a `TypeError` on
  the other record forms.
- **Breaking.** `judge_validation`, `cohens_kappa`, `length_bias` and the
  `audit` judge check read a masked entry of a numpy masked array as a
  missing label, whatever value sits under the mask. On ten items with
  one human label masked, 0.6.0 `cohens_kappa` counted the masked entry as
  a category of its own and printed "Cohen's kappa 0.630 (10 items, 2
  raters, 3 categories)", and `judge_validation` gave alpha 0.645 on 10
  items. Both now set the item aside, as they do a None, and give kappa
  0.769 and alpha 0.779 on 9 items with 1 dropped. A masked pick in
  `length_bias` is refused as missing, with its row. A masked length is
  refused as a NaN length is, with its row. The mask is read when the
  masked array is the whole of `lengths`, one row in a list, a tuple, a
  deque or another sequence of rows that numpy stacks row by row, or one
  cell such as `np.ma.masked`. On 30 pairs given as one masked array, or
  as a list, a deque or another sequence of masked rows, 0.6.0 fitted the
  value under the mask, so the odds ratio read 0.66 with 5.0 there and
  0.10 with 5000.0 there. It now raises "lengths must be finite, got nan
  in row 0 counting from 0. Drop each such pair from every argument, or
  give its length." 0.6.0 read a masked cell as NaN with a UserWarning
  about the conversion, and the refusal now comes with no warning. A
  masked array with nothing masked reads as its data. A numpy record among
  the lengths is refused as not a number, masked or not, with no warning,
  as in "lengths must be numbers, got a numpy record with fields 'a' and
  'b' in row 1 counting from 0. Count the characters in each answer and
  pass the counts." So is a cell that holds records, such as an array of
  one record, masked or not, or an object array of one element holding a
  record. A cell that is an object array holding itself ended the process
  with a stack overflow on 0.6.0, and is now refused in words. An array
  of records as the whole of `lengths` gets "... got an array of records
  with fields 'a' and 'b'. Pass the two lengths of each pair as plain
  numbers, in an (n, 2) array or a two-column frame.", and one given as a
  row gets the same with its row. 0.6.0 raised a `TypeError` for an array
  of records, whole or as a row, and for a bare record cell with nothing
  masked. It read a bare record cell with a masked field as NaN, with the
  UserWarning, and ran. On a cell that holds records it raised an error
  from numpy for some forms and ran on others.
- **Breaking.** With `level="ordinal"` and word labels in the judge check,
  `audit` raised "level='ordinal' needs numeric ratings, because the
  distance between two ratings depends on their values. Map the labels to
  numbers, or use level='nominal'." It now raises "human labels must be
  numbers at level='ordinal', got the string 'good'. Set
  judge_level='nominal' for labels that are words, or map the labels to
  numbers first". Labels that read as numbers, such as "1", "2" and "3",
  are accepted at that level, as on 0.6.0.
- **Breaking.** `audit` refuses a judge input that is not one label per
  item, such as a DataFrame, a dict, a set or a string, with the message
  the judge functions give, at every level. The refusal comes before the
  order check and before any label is read as a word, and it holds when
  the input's partner is missing too. On 0.6.0 a dict or a set ran at the
  nominal level, read as its keys or in set order, and at
  `level="ordinal"` a dict of numbers raised "level='ordinal' needs numeric
  ratings", from its keys. A one-column frame of numbers raised "human and
  judge must be the same length, got 1 and 12". Each now raises the
  container message, such as "human must be one-dimensional, one label per
  item, got a DataFrame of shape (12, 1). Pass the one column that holds
  the labels, such as df['label']".
- **Breaking.** The critical slice finding in `audit` says where the whole
  eval sits against `judge_threshold`. When the whole eval does not clear
  that line, its action no longer offers labelling or excluding the slice
  as enough. Take a judge drawn to be right 88% of the time on two slices
  of 300 items and 45% of the time on a slice 'hard' of 60 items, with
  `judge_threshold=0.85` and `seed=0`. The interval on alpha runs from
  0.655 to 0.761, and the same labels with no slices give "Judge-human
  agreement is below the working threshold". 0.6.0 gave only the critical
  slice finding. It never named 0.85 and ended "Any ranking that leans on
  this slice is unsupported, whatever the headline agreement says. Have
  humans label that slice, or exclude it and say so, before the comparison
  is used to pick anything." Without slice 'hard' the rest of the data
  still sits below 0.85, at 0.756 to 0.847. The finding now says "Over the
  whole eval it also tracks them less closely than the 0.850 this report is
  holding it to." and ends "Any ranking that leans on slice 'hard' is
  unsupported, and over the whole eval the judge falls short of the line as
  well. Having humans label that slice, or excluding it, does not show that
  the rest of the data clears the line. Run the audit again without that
  slice before the comparison is used to pick anything, and set
  judge_threshold from the decision the judge is used for." When the whole
  eval's interval runs both sides of the line or ends on it, the detail
  says so, and the action says the judge "has not been shown to clear the
  line either". When the whole eval clears the line, the detail adds "Over
  the whole eval the interval on its agreement with the humans sits wholly
  above the 0.667 this report is holding it to, and slice 'hard' does not
  clear that line." and the action keeps "whatever the headline agreement
  says". A threshold other than 0.667 gets the same note on the line as the
  other judge findings. The title and severity are unchanged, so code that
  matches on them still works. Code that matches on the action text will
  stop matching.
- **Breaking.** A slice whose own interval sits wholly above
  `judge_threshold` is no longer a critical finding in `audit`. Take four
  slices of 200 items with alternating labels, a judge that is right on
  every item of three of them and wrong on the first 10 items of 'hard',
  `judge_threshold=0.8` and `seed=0`. Slice 'hard' agrees at 0.900 with an
  interval from 0.839 to 0.950, and the whole eval runs from 0.958 to
  0.988. 0.6.0 gave the critical finding "The judge comes apart on one
  slice of the data", whose action began "Any ranking that leans on this
  slice is unsupported". The summary opened "1 critical finding, 0
  warnings and 0 for context." The finding is now info, titled "The judge
  clears the working threshold", and its detail adds "Slice 'hard' trails
  the rest of the data, and its own interval starts at 0.839, above that
  line too." The summary opens "No critical findings and no warnings." At
  the default threshold the same data gives "The judge tracks the humans".
  `worst_slice` and the module summary still name the slice. The slice
  `worst_slice` names stays critical when its interval touches or crosses
  the line, and so does one read as fixed, which has no interval, or one
  whose interval has no width. Only that slice is read against the line,
  so another slice below the overall interval whose own interval crosses
  the line does not make the finding critical. A pass beside a named slice
  reads the lower of the two lower bounds, the whole eval's and the
  slice's, for its title, its action and the report summary. At the
  default threshold, a slice whose interval does not sit wholly above
  0.800 gives the title "Judge-human agreement clears the floor for
  tentative conclusions". At a line set below 0.667, a slice that does not
  clear 0.667 is named in the report summary. Code that used the critical
  severity to find a weak slice should read `slice_is_distinguishable` and
  `worst_slice`.
- The sdist and the wheel now take a fixed list of files, named in
  `pyproject.toml`. The wheel takes the nine package modules by name. The
  sdist takes the same modules, every Python file directly in `tests/`,
  `examples/` and `analysis/`, the test data, the analysis notes and the
  one analysis output file by name, and `README.md`, `CHANGELOG.md`,
  `LICENSE` and `pyproject.toml`. hatchling adds `.gitignore` and
  `PKG-INFO`. Before, the sdist took every file `.gitignore` did not name.
  A build from a working copy that held `.claude/` and `outputs/` came to
  230 files and 1.8 MB. Notes such as `AGENTS.md`, and `*.tmp` and
  `*.jsonl` files, went in wherever they sat. hatchling also ignores
  `.gitignore` altogether when the checkout sits inside a folder that
  `.gitignore` names, such as `outputs` or `build`. A note or a scratch file
  left in `evalaudit/` went into the wheel too. Both archives are now the
  same wherever the checkout sits. The sdist no longer carries
  `.gitattributes`, `.github/workflows/tests.yml` or `examples/.gitkeep`,
  which the 0.6.0 sdist did. A user of the sdist has no use for them.
  `tests/test_packaging.py` checks the lists, and builds both archives when
  hatchling is installed. A file at the top of the checkout whose name
  starts with LICENSE, LICENCE, COPYING, NOTICE or AUTHORS still ships in
  both, as a license file.
- The dev extra installs `markdown-it-py`, a CommonMark parser that only
  the tests use, to read the Markdown report independently. The test that
  uses it skipped when the parser was missing, and the dev extra did not
  install it, so in a fresh environment it never ran. It now imports the
  parser outright. The package does not import it, and its dependencies are
  still numpy, scipy and pandas. The test corpus of hostile names now
  covers "+" and "1)" at the start of a line, the list markers whose
  escapes no test checked.

### Documented

- The README explains how `audit` infers pairing, the four states of a
  claimed winner, `judge_level`, `InsufficientDataError`, and why an
  unseeded run can print different bounds. Its Coverage section recounts
  the intervals the package builds and how each is checked. Twenty
  intervals are built and seventeen have a coverage test, fifteen by
  simulation and two exactly.
- The 0.667 and 0.800 lines are described everywhere as Krippendorff's
  conventional decision lines for drawing conclusions from coded data. The
  README and the `AgreementResult` and `AuditConfig` docstrings list what
  moves the line a study needs, among them what a wrong grade costs, the
  number of items graded twice, the design, missing ratings, how often
  each category is used, the width of the interval and the chance
  correction. No summary changed because of this.
- The Bradley-Terry gap intervals are pointwise, and the docs now say what
  that costs. In simulations with six models, the 95% intervals covered
  their own gaps 93.9% to 94.9% of the time, averaged over the fifteen
  pairs, and all fifteen covered at once in
  57% to 63% of benchmarks. With six equally strong models at least one
  pair came out separable in 38% to 43% of benchmarks.
  `examples/simultaneous_coverage_study.py` reproduces these figures. The
  `BTResult` docstring gives that last figure and its design beside
  `n_separable`, and the summary says the count is read pair by pair, as
  described under Changed.
- `slice_is_distinguishable` gives the measured rate at which a judge that
  is equally good on every item gets a slice named, so every slice named is
  a false one. These figures are shares of 1,000 simulated evals at 95% with
  two labels used equally often. With an 85% accurate judge the rate was
  0.2% at 5 slices of 30 items, 2.2% at 10, 9.3% at 20 and 28.4% at 40, and
  1.7% at 10 slices of 50. With a 95% accurate judge it was 0.1%, 0.6%,
  3.6%, 14.2% and 0.6%. It passes 5% at 20 slices with the 85% judge and at
  40 slices with either one. With the 85% judge and one label four times as
  common as the other it was 6.8% at 10 slices and 47.2% at 40, and with the
  95% judge 1.7% and 18.0%. 100 items in each of 40 slices still gave 27.2%
  with the 85% judge. Nothing adjusts for the number of slices. The 0.4.0
  notes called the rule conservative, and that holds only for a few slices.
  Cut the items into a few slices of 30 or more, and with 10 or more check a
  named slice on fresh items before acting on it. Thin slices are called
  provisional by chance far more often, in 2.3% of evals at 10 slices of 20
  items, 16.9% at 20 slices of 10 and 86.8% at 40 slices of 5, all with the
  85% judge. `examples/slice_naming_study.py` reproduces these figures.
- The coverage tests pass when coverage lands in a band derived from
  binomial arithmetic, shown in each test's docstring. The bands used to be
  set by eye. New tests check the Student-t and Welch intervals and the two
  kappa intervals by simulation, and the Wilson, Clopper-Pearson and score
  intervals exactly. `examples/coverage_validation_study.py` holds the
  longer runs.
- `compare_paired` says that on 0/1 scores its verdict reads Tango's
  interval while `p_value` comes from McNemar's test, and that the two can
  disagree near zero. Every function states how it treats missing data.
- `compare_paired` says that it pairs items by position. The first score of
  a goes with the first score of b. A pandas index is never used to align
  the two, and it is read only to refuse two Series whose indexes hold a
  shared label at different positions, as described under Fixed.
  `judge_validation`, `cohens_kappa` and `length_bias` say the same of
  their labels and name every pair the check compares, `judge` with
  `slices`, `item_ids` with each label input, and `lengths` with
  `human_preferences` among them. They also say that a single value is
  refused, and how a masked entry is read. `judge_validation` says that
  `item_ids` given as a pandas Index is checked by its values against each
  label index other than the one pandas gives a Series built without one,
  and that a pandas Index of labels pairs by position as a list does.
- The signed-rank test and its interval disagree often on rating scales,
  since many differences tie. In `examples/wilcoxon_likert_study.py`, 2,000
  samples per scale, they disagreed on 27.0% of samples on a 5-point scale,
  52.5% of the rejections, and on 19.3% on a 7-point scale, 35.8% of the
  rejections. On continuous scores they never disagreed. In every
  disagreement the test rejected and one end of the interval sat exactly
  on zero, and the summary flagged each one. The docs no longer say the two
  always agree.
- The minimums under Fixed refuse samples on which no test could reject.
  They do not make small-sample bootstraps accurate, and the
  `compare_paired` and `compare_independent` docstrings give the measured
  rates. In `examples/small_sample_bootstrap_study.py`, 4,000 samples per
  size with no difference at all, the 95% paired bootstrap still excluded
  zero on 13.6% of samples at the minimum of 6 items, falling to 9.6% at
  12 and 7.0% at 20. Independent groups of 2 and 8 excluded it on 23.9%, 3
  and 5 on 16.4%, 4 and 4 on 14.4%, 5 and 5 on 12.8%, and 3 and 10 on
  15.9%. Groups of 2 and 7, which are refused, gave 24.4%, so no simulated
  rate separates refused sizes from accepted ones, and the refusals no
  longer quote one. At 99% the paired bootstrap at its minimum of 8 items
  excluded zero on 5.5%, against a nominal 1%.
- The `detectable_effect` docstring gives the exact power of the shipped
  McNemar test at the difference Connor's formula reports for 80% power,
  at a 5% level and a 30% discordance rate. It is 0.757 at 100 pairs,
  0.770 at 220, 0.779 at 500, 0.784 at 1,000 and 0.789 at 2,000, summed
  over every table. The docstring used to give one simulated figure,
  "about 0.784", with no eval size. `examples/mcnemar_power_study.py`
  reproduces the figures in a few seconds. Across those sizes the
  shortfall falls as the eval grows, though not at every size between
  them, since 200 pairs give 0.7705 and 220 give 0.7696. Below 100 pairs it
  has no steady trend. The power is 0.760 at 24 pairs, 0.772 at 30, 0.765
  at 50 and 0.763 at 70. The test rejects on whole counts of discordant
  pairs, and below 25 of them it is the exact binomial, whose p-values
  move in coarse steps. The docstring and the study say so, and the study
  prints those rows too.
- The `min_sample_size` docstring says what composing it with
  `detectable_effect` gives back. Fed a difference in reach that
  `detectable_effect` reports for n items, it returns n or slightly more,
  since sizes round up to whole items and the exact size can land a hair
  above a whole number. On a paired design that is n or n + 1. On an
  independent design, in the same direction, each group comes back as
  n / 2 rounded up or one item more, so an odd total comes back one higher
  and an even total comes back as it was or two higher. That holds at
  every power and level, on evals up to a billion items. Every size from 2
  to 400 was checked at 13 powers from 6% to 99% and 5 levels from 0.1% to
  20%. Past a billion items, rounding in the search for an independent
  difference can move the answer a few items either way, and a paired
  answer keeps to n or n + 1 up to about 10**15 pairs. `detectable_effect`
  can report a drop, and `min_sample_size` sizes a rise when one fits, so
  pass 1 minus the baseline to size a drop. The same slack was there on
  0.6.0. On a paired eval of very few pairs at a power or level away from
  the defaults, 0.6.0 also reported a wrong root, and `min_sample_size`
  sent it back 2 to 27 pairs higher on that grid. That is fixed, as
  described under Fixed.
- Agreement intervals on few items cover less than they claim. In
  `examples/small_n_agreement_coverage_study.py`, 4,000 samples per size at
  95%, with a sample that has no interval counted as a miss, Cohen's kappa
  covered 42.5% at 10 items, 81.3% at 20, 90.5% at 30, 92.5% at 40 and
  94.0% at 60. Krippendorff's alpha with two raters covered 42.2%, 80.9%,
  90.4%, 92.9% and 93.4% at the same sizes, and judge-human alpha 81.5% at
  20 items and 93.0% at 40. Fleiss' kappa with three raters covered 83.3%
  at 10 items, 92.3% at 20 and 94.3% at 30. At 20 items 9% of samples had
  no interval, and the true value sat below the lower bound in about 5.5%,
  where 2.5% is the target. The README and the docstrings give these
  figures, and two new coverage tests check the 20-item figures for kappa
  and alpha. A kappa on a single item comes back with no interval, as on
  0.6.0, and the docs say it is no reliability estimate.
- The alpha, judge-human alpha, Fleiss' kappa and Bradley-Terry gap
  intervals are checked against jackknife and Wald intervals on large
  samples, so a test now fails if one is built at the wrong level.
- The band arithmetic in two coverage-test docstrings is corrected. The
  Welch and `length_bias` docstrings gave the standard error where they
  meant 3.29 times it, so the bands they printed were narrower than the ones
  the tests use. That correction changed no test. The `length_bias` test now
  checks the profile likelihood interval, as the next entry describes.
- `examples/length_bias_study.py` measures the `length_bias` interval and
  p-value on 10,000 datasets at each size. It covered 95.14% at 10 pairs,
  93.32% at 20, 94.15% at 40, 94.87% at 100 and 95.17% at 200. At 10 pairs
  8.64% of datasets had no interval. A judge that ignores length was flagged
  on 9.09%, 6.88%, 5.80%, 5.18% and 5.18%. It also gives the p-value for
  each place one contrary pick can fall among 40 pairs, beside the Wald
  p-value 0.6.0 gave. And it gives how often a judge that takes the longer
  answer on 75% of pairs at any gap goes unseen. The coverage test for
  `length_bias` now checks the profile likelihood interval, which
  `examples/coverage_validation_study.py` measured at 95.37% with 200 pairs
  and 94.30% with 60.
- Docstrings no longer cite internal rule numbers that a reader could not
  look up. Each rule is stated in words where it applies.
- `examples/interval_method_study.py` no longer says Tango's interval and
  McNemar's p-value cannot contradict each other. They disagree on 100 of
  the 5,150 splits it lists, and the summary says so on each.
- `analysis/mt-bench.md` and `analysis/README.md` say the case study ran on
  evalaudit 0.4.0 from PyPI, and 0.2.1 for one script, and that a re-run on
  a later version can print some figures differently. No figure changed. A
  few sentences that read as claims about evaluation in general now say
  they are about MT-Bench. The opening no longer ranks MT-Bench among other
  datasets, and the sentence on how the coding of a win changes agreement
  now asks that a figure for MT-Bench state its coding, where it made a
  claim about papers in general.
- The `audit` docstring describes the order check as it runs. It said the
  index of a pandas Series is not read and that only the same labels in
  another order are refused. It now says the index is read for that one
  check, that two indexes holding a shared label at different positions
  are refused, that indexes sharing no label pair by position, and which
  judge inputs get the same check. It says a separated length fit counts
  only when a judge that ignores length would split the pairs that
  cleanly with exact probability at most 1 - confidence, where it said a
  separated fit is flagged with its direction. It now also gives the
  position check's minimum, 6 decisive judgements at 95%, the `n_boot`
  floor, that a borderline margin is read as a null one by the power
  check, and how alpha that no resample can move is read. The
  `AuditConfig` docstring says the default `n_boot` of 1000 is below the
  floor above 99.8% confidence. A private helper said each `n_boot` message
  kept its 0.6.0 opening, and only one does.

### Removed

- Nothing.

### Known limitations

The docstrings state each of these limits except the last seven, which the
final checks before this release found. None is fixed in this release. Where
a script under `examples/` reproduces the figures, the entry names it.

- The percentile bootstrap runs narrow on few items. In `score_ci` the 95%
  interval held the true mean of normal scores on 49.2% of samples at 2
  scores, 75.5% at 3, 85.4% at 6, 89.4% at 10, 92.1% at 20 and 93.5% at 50,
  and the mean of exponential scores on 46.2% at 2 and 93.0% at 50. The
  summary says so below 20 scores. With no difference at all, the 95%
  interval in `compare_paired` excluded zero on 13.6% of samples at its
  minimum of 6 items, 10.3% at 10 and 7.0% at 20, and the 99% interval on
  5.5% at its minimum of 8. In `compare_independent` it excluded zero on
  23.9% of samples with groups of 2 and 8, 14.4% with 4 and 4 and 8.8% with
  10 and 10. The minimums refuse only samples on which no test could reject.
  On exponential scores the independent bootstrap covered 92.6% with groups
  of 25 and 60 and 94.5% with 100 and 300.
  `examples/small_sample_bootstrap_study.py` and
  `examples/independent_bootstrap_coverage_study.py` reproduce these
  figures.
- On paired 0/1 scores the verdict reads Tango's interval, and `p_value`
  comes from McNemar's exact or continuity-corrected test. The two can
  disagree near zero. Four discordant pairs all one way give an interval
  that clears zero and an exact p-value of 0.125. Over all 5,150 splits of 1
  to 100 discordant pairs, the 95% interval cleared zero on 3,836, and the
  p-value was 0.05 or more on 100 of those. The summary calls the direction
  borderline there.
- The score interval in `compare_independent` still clears zero more often
  than its level on small groups, at the rates given under Changed. The
  check against Fisher's exact test changes the summary and `audit`. It
  does not change `ci_low`, `ci_high` or `crosses_zero`, so code that reads
  the interval directly gets the interval's own rate. Read `exact_p_value`
  beside it, or the summary. The check costs power. With 58 items in each
  group at 50% and 75%, the size `min_sample_size(mde=0.25, baseline=0.5,
  paired=False)` gives for 80% power, the interval clears zero on 79.9% of
  samples and a winner is named with no borderline sentence on 74.3%.
- The signed-rank test and its interval disagree often on rating scales,
  since many differences tie. In `examples/wilcoxon_likert_study.py` they
  disagreed about zero on 27.0% of 5-point samples, 52.5% of the samples
  where the test rejected, and on 19.3% of 7-point samples, 35.8% of
  rejections. The summary flags each one.
- The storage bound on float32 and float16 scores has the limits given under
  Fixed. A float32 tenth below 1 carries at most 3e-8, and a mean of such
  tenths one step from zero still reads as a difference on 1,600,001 scores.
  A float16 tenth below 1 carries up to 2.4e-4, so float16 tenths depart
  from whole points from a few hundred items on, as in the 800-item example
  there. The bound cannot tell which values a type holds exactly, so a mean
  of float32 half points near 1e6, of float16 halves near 512 or of float16
  multiples of 2^-20 can read as zero. Pass such scores in float64.
- Two float64 labels that both store as one float32 value are one label only
  when that float32 value is among the labels compared. On six items where
  one human label is 0.10000000149011612 and the judge's is 0.1,
  `judge_validation` gives an accuracy of 66.7%. A seventh item labelled 0.1
  by both sides, with the human's 0.1 in float32, takes it to 85.7%, and the
  same item in float64 takes it to 71.4%. Give every label one type.
- Agreement intervals on few items run narrow. In
  `examples/small_n_agreement_coverage_study.py`, counting a sample with no
  interval as a miss, the 95% interval on alpha from two raters held the
  population value in 81% of samples at 20 items, 90% at 30, 93% at 40 to 60
  and 94% at 80 and 120. Cohen's kappa held it in 81% at 20 items, 90.5% at
  30, 92.5% at 40 and 94% at 60 to 120. Judge-human alpha held it in 81.5%
  at 20 and 93% at 40. Fleiss' kappa from three raters held it in 83% at 10,
  91% at 15, 92% at 20 and 94% to 94.5% at 30 to 100. With two raters or a
  judge at 20 items, 9% of samples had no interval, and the population value
  sat under the lower bound in 5.5% to 5.7% of samples, where 2.5% is the
  target. A lower bound from fewer than about 40 items reads as more
  reassuring than the data support. A kappa on one item has no interval and
  is no reliability estimate.
- Kappa and alpha move with how often each category is used. Two raters who
  agree on 90 of 100 items score kappa 0.800 and alpha 0.801 when both
  categories are used equally often, and kappa 0.444 and alpha 0.447 when
  one category takes 90% of the ratings.
- Nothing tests whether a leave-one-out alpha moved by more than noise, so
  the `rater_agreement` summary lists them and names no rater. The rule
  withdrawn in 0.4.0 fired in 4.2% of 500 simulated evals with three raters
  on 60 items who differ only by chance, and in 32.0% when the third rater
  graded a fifth of the items. Items that should tie in `item_disagreement`
  on decimal grades such as 0.1 can differ in the last digit, and so in
  order.
- Each Bradley-Terry gap interval is pointwise, and `n_separable` counts
  pairs one at a time. With six equally strong models, at least one of the
  fifteen pairs came out separable in 38% to 43% of benchmarks in
  `examples/simultaneous_coverage_study.py`.
- Just above its minimum of decisive items, 6 at 95%, `bradley_terry` still
  separates equal models too often. In
  `examples/pairwise_few_items_study.py`, with four equal models and one
  judgement per pair per item, a 95% interval separated 10.5% of pairs and
  gave 40.2% of boards a false separation at 6 items, 7.8% and 30.6% at 12,
  and 6.0% and 24.0% at 40. With five judgements per pair per item it was
  13.0% and 44.5% at 6 items and 5.9% and 24.5% at 40. The minimum counts
  items over the whole board, so a model judged on a few items of a large
  board passes it. In the one such design the study ran, that model was
  falsely separated on 3.7% to 5.7% of its pairs, and the study does not
  show that every design does as well.
- With `resample="comparisons"`, `bradley_terry` treats judgements of one
  prompt as independent, and its intervals run narrow where prompts carry
  many comparisons. On simulated boards shaped like MT-Bench, with a
  prompt-level spread of 0.5 on the log-odds scale, its gap intervals were
  82% as wide as the item bootstrap's and covered 88% where 95% was claimed.
  With a spread of 1.0 they were 63.5% as wide and covered 80%.
  `examples/pairwise_cluster_study.py` reproduces these figures.
  `bradley_terry` reads a gap of at most 1e-9 log-odds as zero, since its
  fit stops within that of the maximum. It splits ties as half a win or
  drops them, and Davidson's model, which fits a tie parameter, is not
  built. Reordering rows can change which items a seed draws, which moves
  the intervals by Monte Carlo error.
- `slice_is_distinguishable` does not adjust for the number of slices. In
  `examples/slice_naming_study.py`, with a judge equally accurate on every
  item, a slice was named in 0.2% of evals at 5 slices of 30 items, 2.2% at
  10, 9.3% at 20 and 28.4% at 40 with an 85% accurate judge, and in 0.1%,
  0.6%, 3.6% and 14.2% with a 95% one. At 10 slices of 50 it was 1.7% and
  0.6%. With one label four times as common as the other and the 85% judge
  it was 6.8% at 10 slices of 30 and 47.2% at 40. 100 items in each of 40
  slices still gave 27.2%. Thin slices were called provisional in 2.3% of
  evals at 10 slices of 20 items, 16.9% at 20 slices of 10 and 86.8% at 40
  slices of 5. Cut the items into a few slices of 30 or more, and with 10 or
  more check a named slice on fresh items before acting on it.
- In `judge_validation` each slice's alpha is computed on the labels that
  slice used, so slices with different label sets are not on quite the same
  footing. The human baseline takes nominal labels only. Under `ties="drop"`
  a judge that ties on the hard items is scored on the easy ones, and the
  summary says when that rule set items aside. The baseline interval leaves
  out draws where either alpha is undefined. Those are draws where every
  human label was the same, so leaving them out leans the interval toward
  the judge. Below 90% usable draws there is no interval and no verdict.
- The randomised branch of `position_bias` cannot tell whether the order
  really was randomised. If one system sat first every time, a position-A
  rate above a half is what a better system produces, and the summary says
  so. The check needs 6 decisive judgements at 95%. In a study that ran both
  orders, 1 to 5 flips cannot show a lean however many pairs ran.
- The likelihood ratio test in `length_bias` runs liberal on few pairs. A
  judge that ignores length was reported as associated with it on 9.1% of
  datasets at 10 pairs, 6.9% at 20, 5.8% at 40 and 5.2% at 100 and at 200,
  where 5% is the target. On so few pairs one pair out of order can read as
  stronger evidence than none. With 7 pairs, 3 picks of A and distinct gaps,
  a clean split has an exact chance of 0.057 and does not count at 95%, and
  the same picks with the two pairs at the cut swapped give a p-value of
  0.032, which does. The 95% interval covered 95.1% at 10 pairs, 93.3% at 20
  and 94.2% at 40, and at 10 pairs 8.6% of datasets split cleanly and had no
  interval. `examples/length_bias_study.py` reproduces the rates.
- Both `length_bias` fits read the size of the gap, and they can miss a
  judge that picks the longer answer at the same rate whatever the gap. A
  judge that picked the longer answer on 75% of 100 pairs at any gap was
  missed on 1.4% of 4,000 datasets when the gaps were normal, 8.8% when they
  were log-normal with a log SD of 1 and 44.4% with a log SD of 2. A sign
  test on the count of longer picks missed it on 0.1% in each case. The
  summary always gives the share of pairs where the judge picked the longer
  answer, and that is the figure to read for such a judge. Where length
  tracks quality closely, the disagreement fit stays positive for a judge
  with no length preference. Both fits measure association, and neither
  shows that length caused a choice. The summary calls the unit characters
  whatever unit the lengths were given in.
- `detectable_effect` and `min_sample_size` use Connor's normal
  approximation for paired data, and the shipped McNemar test can fall short
  of it. At 80% power, a 5% level and a 30% rate the shipped test has a
  power of 0.757 at the reported difference on 100 pairs, 0.770 on 220 and
  0.789 on 2,000. At 80% power and a 5% level it fell short at each of 3,929
  settings from 12 to 2,000 pairs and rates from 2% to 90%, with power from
  0.706 to 0.795. At other powers and levels it can land on either side,
  such as 0.936 on 50 pairs at 90% power and a 20% rate. Below about a dozen
  pairs the approximation can be far off either way. `min_sample_size(0.9,
  discordance_rate=0.9)` returns 6 pairs, where the shipped test has a power
  of 0.531. At a level between about 1.2e-7 and 1.6e-6 the test cannot
  reject on a few counts from 25 pairs, so at 1e-6 and a rate of 1 the
  difference `detectable_effect` reports for 24 pairs comes back from
  `min_sample_size` as 26. The independent figures assume two groups of the
  same size, and unequal groups can have noticeably less power. Power for
  McNemar's test is a guide to how often Tango's interval, which the paired
  verdict reads, clears zero. It is no promise.
  `examples/mcnemar_power_study.py` reproduces the McNemar figures.
- On a paired design the `audit` power finding calls an eval large enough
  only where the shipped McNemar test reaches the power at the rate the
  finding reads. A measured rate is an estimate, and the verdict reads the
  test at that estimate. Above 3,000 pairs, and where the rate or the effect
  needs more digits than the exact sum allows, a power near the target is
  read from the float sum as it stands. That sum came within 5e-15 of the
  exact power on every setting checked, up to 20,000 pairs, so a shortfall
  that small could pass there. A finding that falls short on the normal
  approximation at an effect below the rate is not checked against the
  shipped test, so it can be critical where that test reaches the power. One
  system scored on 20 items with `paired=True`, `discordance_rate=0.45`,
  `power=0.9` and `effect_of_interest=0.4365` gets a finding titled "This
  eval had under 90% power for the effect at issue", and the shipped test
  has 90.3% power at the effect. On an independent design the verdict reads
  the normal approximation of the pooled test, which was set against that
  test's exact power only at baselines of 0% and 100%.
- The nominal perfect-record bound in `audit` assumes contested items carry
  no more ratings than the most any item carries. A design that sends only
  contested items to extra raters breaks it. With a third rater giving a
  third label on each contested item, a perfect record passed a population
  0.001 below the line on up to 6.4% of samples at 95% and a line of 0.667,
  and on up to 10.3% at a line of 0.9. The reading of a record is not
  monotone in the evidence in four known cases, which the entry under Fixed
  gives with figures. In one of them a third rater who agrees on one of 40
  items takes the bound from 0.857 to 0.786.
- `audit` takes two score lists of equal length as paired when `paired` is
  None. Equal length does not show that the items match. The findings and
  the report summary say the pairing was inferred, and `paired=False` or
  `paired=True` settles it. The default `n_boot` of 1000 is below the floor
  of one resample in each tail above 99.8% confidence, so set `n_boot`
  there. The 0.667 `judge_threshold` is a convention from human coding that
  nobody has validated for LLM judges, so set it from what the decision can
  tolerate.
- An independent-design power finding can print the effect at issue at two
  precisions. The first sentence prints it to the place where it parts from
  the smallest difference, and the note on why the effect is sized as a drop
  prints it at one decimal place. With two systems that each pass 28 of 30
  items, `paired=False` and `effect_of_interest=0.2897`, the finding says
  "The effect at issue is 28.97 points" and then "On a 93.3% baseline a rise
  of 29 points would put the other pass rate above 100%". Both figures are
  the same effect.
- `length_bias` reads a numpy datetime64 length as a count of days, so
  `np.datetime64('2020-01-01')` in a row is fitted as a length of 18,262. An
  `array.array('u', '11111')` in a row raises numpy's "ValueError: 'u' is
  not a valid PEP 3118 buffer format string", which names no row. 0.6.0 did
  both. Pass each length as a plain number.
- The refusals for picks and for index order can print a memory address,
  where the length refusals name such a value by its type. With one
  `object()` among picks of 0 and 1, `length_bias` says it got 3 distinct
  values and lists the object by its default repr, which holds its address.
  `human_preferences` does the same. 0.6.0 printed the address there too.
  Two pandas inputs whose indexes hold `object()` labels in a different
  order get the order refusal, which names the first mismatch by those
  reprs. 0.6.0 had no order check and paired such inputs by position. Use
  picks and index labels that are strings or numbers.
- The check against Fisher's exact test has four gaps. Fisher's p-value
  comes from scipy in floating point, and where it equals the level
  exactly, scipy can return it a few units in the last place low, so it
  reads as rejecting. `compare_independent([1, 1, 0, 0], [0] * 12)` has an
  exact p-value of 1/20 and names System A with nothing added at 95%,
  while `compare_independent([1], [0] * 19)`, also at exactly 1/20, reads
  as borderline. No test pins how a p-value equal to the level reads. A
  `ComparisonResult` built by hand with `exact_p_value` set on a method
  other than the score method prints the score-interval and Fisher
  sentences. The package never builds one. `method="bootstrap"` on 0/1
  groups has no such check, so `compare_independent([1, 1, 1, 1], [1, 0,
  0, 0], method="bootstrap", seed=0)` names System A with nothing added,
  where Fisher's test gives p=0.1429. The power that `detectable_effect`,
  `min_sample_size` and the `audit` power finding report on an independent
  design is for the z test, and their summaries do not mention the check.
- Both archives take any file at the top of the checkout whose name starts
  with LICENSE, LICENCE, COPYING, NOTICE or AUTHORS, since hatchling adds
  such files as license files whatever the include lists say. A stray
  `LICENSE.tmp`, `AUTHORS.md`, `COPYING.txt` or `NOTICE` there goes into
  the sdist and into the wheel's `licenses` folder. `pyproject.toml` sets
  no `license-files` list, which would limit this to `LICENSE`. Build a
  release from a clean checkout.
- `audit` ignores judge data given without its partner. With `slices` and
  no `human` and `judge` labels, or `human_preferences` with no
  `preferences` and `lengths`, the judge and length checks are listed among
  those that could not run for lack of data, and nothing names the key
  that went unused. 0.6.0 did the same. Pass each key with its partner.
- CI runs the tests on Python 3.9, 3.11 and 3.12, on Ubuntu alone. Python
  3.10 and 3.13 are not in its matrix, and neither are Windows and macOS.
  It installs the package in editable mode with the newest numpy, scipy and
  pandas each Python can take, so it never tests the built wheel or the
  sdist, nor the oldest versions `pyproject.toml` accepts. On 3.9 the
  `choix` checks skip, since `choix` needs Python 3.10. The checks in
  `tests/test_packaging.py` that read `pyproject.toml` need Python 3.11,
  and its two tests that build the archives skip wherever hatchling is not
  installed. The dev extra does not install it.

## [0.6.0] - 2026-10-26

Most of this release is text, and most of it changes what a summary or a
message prints. Missing and infinite scores are now refused where they used
to give NaN bounds that read as clearing zero. `audit` stops sizing the
power check on two unequal groups, stops raising when two systems never
disagree, and names the side a position-biased judge favours. The judge's
summary without a human baseline no longer reads Krippendorff's lines as a
verdict on the judge. Rates near 0% and 100% print enough digits to stay
off the end they have not reached. Anything that matches on the old
sentences will stop matching. Every entry was checked by running the same
calls against the v0.5.0 tag and against this tree. Three entries were first
written at commit 898a9cb and changed after it, and each one says how.

### Changed

- Nothing.

### Added

- Nothing.

### Fixed

- **Breaking.** `JudgeValidation.summary()` without a human baseline no
  longer reads Krippendorff's lines as a verdict on the judge. Those lines
  were set for human coders, and `AuditConfig` already says a judge's
  threshold should be set from the decision the judge is used for. The
  sentence "The judge is not a stand-in for the humans at this level." is
  gone. Every band sentence, including the one printed when there is no
  interval, is now followed by "These lines were set for human coders, and
  how closely a judge has to agree depends on the decision it is used for.
  Calling judge_validation with a human_baseline measures the judge against
  a second human instead." Judge labels with alpha 0.405 and an interval of
  0.269 to 0.525 on 200 items printed "The whole interval sits below 0.667,
  the conventional floor for drawing any conclusion from coded data. The
  judge is not a stand-in for the humans at this level." They now print "The
  whole interval sits below 0.667, the conventional floor for drawing any
  conclusion from coded data. These lines were set for human coders, and how
  closely a judge has to agree depends on the decision it is used for.
  Calling judge_validation with a human_baseline measures the judge against
  a second human instead." `audit` carries the judge's summary word for
  word, so its judge findings carry the new sentences too. The one exception
  is the finding for undefined agreement, which has no band sentence. The
  action text of two judge findings, "Judge-human agreement is below the
  working threshold" and "The data cannot show that the judge clears the
  working threshold", was shortened, because the summary now makes the point
  that a judge's threshold depends on the decision. `rater_agreement` and
  the summary with a baseline are unchanged. Anything matching on the old
  sentences will stop matching.
- **Breaking.** `score_ci`, `compare_paired`, `compare_independent` and
  `audit` now raise `ValueError` on a NaN or infinite score. They used to
  carry it into the mean and return NaN bounds. A NaN bound fails every
  comparison with zero, so the margin read as clearing zero. `audit(scores=
  {"A": [0.2, nan, 0.8], "B": [0.1, 0.3, 0.7]})` reported "The headline
  margin clears zero" off a margin nobody measured. It now raises "scores for
  A must be finite numbers, got 1 missing or infinite value, at position 1.
  Drop or fill that item before computing an interval". With two or more
  such values the message counts them and points at the first, as in "got 2
  missing or infinite values, the first at position 0. Drop or fill those
  items before computing an interval". The compare functions name the
  argument, `a` or `b`, in place of the system. As first written for this
  release, the message for a single value read "got 1 missing or infinite
  value(s), the first at position 1. Drop or fill those items".
- **Breaking.** `audit` no longer runs the power check on two independent
  groups of 0/1 scores with different sizes. The power arithmetic assumes
  equal groups, and the audit passed it the total, so it split the items
  evenly. Groups of 10 and 990 were read as 500 in each, and with an effect
  of interest of 0.15 the report said "This eval was large enough for the
  effect at issue". With the 990-item group at a 50% pass rate and the
  10-item group 15 points above it, the shipped test has about 13% power.
  The check now lands in `not_run` with "The two groups have 10 and 990
  items. The power arithmetic here assumes equal groups, and splitting the
  total evenly would overstate what the smaller group can find. Nothing to
  report rather than a figure that does not apply." Equal groups are
  unchanged. Scores that are not 0/1 keep the reason 0.5.0 gave, "The power
  arithmetic here is for pass rates and these scores are not 0/1. Nothing to
  report rather than a figure that does not apply.", whatever the group
  sizes. As first written for this release, the check for unequal groups
  ran first and gave groups of continuous scores the reason about group
  sizes instead.
- `audit` no longer raises when two paired binary systems agree on every
  item. The measured discordance rate of zero went to `detectable_effect`,
  which refuses it, so `audit(scores={"A": [1, 0] * 50, "B": [1, 0] * 50})`
  raised `ValueError`. The power check now lands in `not_run` with "The two
  systems never disagree on an item, so there are no discordant pairs and
  paired power has nothing to run on. The eval cannot say which system is
  better from these items." The other checks report as usual.
- **Breaking.** The `audit` position finding now names the side the judge
  favours. Its title was always "The judge favours whichever answer it reads
  first", even for a judge that picked the second answer in all 100 pairs,
  whose detail already said "second". That judge now gets "The judge
  favours whichever answer it reads second". A judge that favours the first
  answer gets the same title as before.
- **Breaking.** `JudgeValidation.summary()` on a result with no item left
  said "One item cannot carry a reliability estimate" and printed "Plain
  accuracy is nan%". `judge_validation` refuses such data with "no item
  carries a label from both sides", so only a `JudgeValidation` built by
  hand reaches this. Built with `agreement` and `accuracy` NaN, `n_items=0`
  and `n_dropped=2`, it now reads "Judge and human agreement is undefined
  (nominal, 0 items). No item has a label from both sides, so there is
  nothing to compare and no number to report. Label more items and run this
  again. 2 items were set aside because one side had no label."
- **Breaking.** `JudgeValidation.summary()` explained an alpha left
  undefined by labels that never varied with "This comes from a rubric with
  one label in it." The data shows only that one label was used, and the
  rubric may have had others. On `judge_validation([1] * 40, [1] * 40)` it
  now reads "This comes from both sides using one label throughout." The
  `audit` finding for undefined judge agreement carries the new sentence.
- **Breaking.** `PowerResult.summary()` said "about 0 discordant pairs, and
  McNemar reads only those" when the expected count rounded to zero.
  `detectable_effect(2, discordance_rate=0.25)` expects 0.5 discordant
  pairs, which rounds to 0. Its summary now reads "At a 25% discordance rate
  that is under one discordant pair on average, and McNemar reads only
  discordant pairs. Items where the two systems agree carry no information
  about which one is better." Counts of one or more print as before. The
  `audit` power finding carries the new sentence.
- **Breaking.** `PowerResult.summary()` printed rates to one decimal place,
  so a positive rate could print as 0% and a rate below 1 as 100%.
  `detectable_effect(1000, alpha=0.0004, discordance_rate=0.3)` said "a 0%
  significance level" and now says "a 0.04% significance level".
  `detectable_effect(1000, power=0.9996, discordance_rate=0.3)` said "At
  100% power" and now says "At 99.96% power". A positive rate that rounds to
  0% now prints with two significant figures. A rate below 1 that rounds to
  100% prints its gap from 100% to two significant figures, so the float
  just below 1 prints as 99.999999999999989%. Exactly 0 and 1 print as 0%
  and 100%, and every other rate prints as before. The `audit` power finding
  carries these summaries.
- **Breaking.** `bradley_terry` with `resample="items"` said "the first
  between" when one comparison had no `item_id`, as if several did. With one
  missing id it now reads "item_id is missing on 1 of 2 comparisons, the one
  between 'a' and 'b'." Two or more missing ids keep "the first between".

### Documented

- The two-sample bootstrap in `compare_independent` covers less than it
  claims on skewed scores with small groups. In 5,000 simulated evals per
  setting, a 95% interval on exponential scores covered 92.6% of the time
  with 25 and 60 items, 93.0% with 40 and 120, and 94.5% with 100 and 300,
  each with a Monte Carlo standard error between 0.3 and 0.4 points. On
  normal scores with 30 and 90 items it covered 94.1%. The docstring and
  README now say so, and `examples/independent_bootstrap_coverage_study.py`
  reproduces the figures with its seeds, settings and recorded output.
  0.5.0's README said nothing pinned this interval's bounds. Tests now match
  its bounds against a separate implementation and against Welch's interval
  on a large normal sample. They also check its coverage on normal data and
  guard the skewed-data shortfall from growing. As first written for this
  release the figures were about 92%, about 93% and about 94.5%, from a
  5,000-trial run whose seed was not recorded. That run cannot be repeated,
  so those figures have no reproducible source. That does not show they were
  wrong, and the recorded run gives the same 94.5% with 100 and 300 items.
- The `bradley_terry` docstring said the prompt-level spread on MT-Bench was
  not measured, and stopped there. It now also says what was measured. On
  the MT-Bench human votes, with the item bootstrap clustered on
  question_id, seed 0 and 2,000 resamples, the mean gap-interval width over
  the fifteen pairs was 1.58 times the comparison bootstrap's mean. That is
  one run of each, a ratio of means rather than a per-pair figure, and not
  an estimate of the spread.
- `analysis/mt-bench.md` said that correcting for clustering "widens every
  gap interval by a factor of 1.58". The 1.58 is the ratio of the mean
  gap-interval widths over the fifteen pairs, and single pairs vary around
  it. The section now says so and carries a dated correction. No figure
  changed.

### Removed

- Nothing.

## [0.5.0] - 2026-09-26

`judge_validation` can now measure the judge against a second human. Most
of the rest is text. Several printed sentences change, most of them for
hyphens and plurals, and one `audit` finding changes severity. Figures
change in one case. In the both-orders design, `position_bias` now scores a
pair judged more than once in an order when its first two reversed
judgements held a tie and a later two did not. That moves the count of
pairs scored, the consistency rate and its interval, and the figures on the
flips. A pair judged once in each order scores as before. Anything that
matches on the old sentences will stop matching. Every entry was checked by
running the same calls against the v0.4.0 tag and against this tree.

### Changed

- Nothing.

### Added

- `judge_validation(..., item_ids=None, human_baseline=None, ties=None)`
  measures the judge against a human baseline. `human_baseline` is a frame
  with `item_id`, `cluster_id`, `rater_id` and `rating`, one row per human
  rating, and `item_ids` names the item at each position of `human` and
  `judge`. The result carries judge-human and human-human alpha on the same
  items, and a percentile interval on judge-human minus human-human that
  resamples whole clusters. The verdict reads that interval and nothing
  else, and is called provisional when it rests on fewer than 30 clusters.
  The interval is refused when fewer than 90% of resamples leave both
  alphas defined.

  `ties` is required with a baseline. `"category"` keeps a tie as a label of
  its own and `"drop"` sets it aside as no label, and the choice applies to
  every figure in the result, the headline included. Baseline items are set
  aside by three rules in a fixed order, and the summary counts what each
  one took. A baseline supports only `level="nominal"`. On the MT-Bench
  human judgements the figures reproduce `analysis/mt-bench.md` to the third
  decimal. The new arguments are refused, each with its own message, in the
  combinations that cannot work, such as `ties` or `item_ids` without a
  baseline. Missing values in `item_id`, `cluster_id`, `rater_id` or
  `item_ids` are refused, and the message names the column, the count and
  where the first one is. Every check on the baseline runs before anything
  is resampled.

- `JudgeValidation.n_dropped_ties`, `JudgeValidation.ties`, eleven fields
  that start with `baseline_`, and the properties `has_baseline` and
  `has_baseline_interval`. The new fields are the last in the dataclass and
  have defaults, so building a `JudgeValidation` by position with 0.4.0's
  fields still works. A call that passes none of the three new arguments
  returns the same numbers as 0.4.0.

### Fixed

- **Breaking.** `JudgeValidation.summary()` said "No interval was computed,
  so nothing here is placed against sampling error." when the resamples had
  been drawn and too few of them left alpha defined. On three items, two of
  them unanimous, with `n_boot=2000` and `seed=0`, it now reads "There is
  no interval on that alpha. 591 of 2000 resamples left it undefined, above
  the 10% this reports through. Those are the resamples where every label
  was the same, so percentiles of the rest would understate the upper
  bound." When one resample is left undefined it reads "That is the
  resample where every label was the same", and when only one was drawn
  the count reads "1 of 1 resample". With `n_boot=0` it still says no
  interval was computed. The `audit` judge finding carries the new
  sentence.

- **Breaking.** The `audit` finding on a margin whose interval clears zero
  opened "This is the margin between new and old, and it survives the
  fit." No model is fitted there. It now reads "This is the margin between
  new and old, and its interval excludes zero."

- **Breaking.** A count or figure of one was printed with a plural noun, or
  with a verb or pronoun that assumed more than one. Each now takes the
  singular. Anything other than one prints as before.

  - `ScoreCI.summary()`. "With only 1 observations" now reads "With only 1
    observation", and "The interval spans 1 points." now reads "The
    interval spans 1 point."
  - `ComparisonResult.summary()`. "1 of 1 items changed between systems."
    now reads "1 of 1 item changed between systems."
  - `KappaResult.summary()`. "(1 items, 2 raters, 2 categories)" now reads
    "(1 item, 2 raters, 2 categories)".
  - `AgreementResult.summary()`. "1 of 1 items graded more than once" now
    reads "1 of 1 item graded more than once". Where the interval is
    refused, "1 of 1 resamples came back undefined" now reads "1 of 1
    resample came back undefined", and after one undefined resample "Those
    resamples are the unanimous ones" now reads "That resample is the
    unanimous one".
  - `BTResult.summary()`. With two models, "0 of 1 pairs is separable" now
    reads "0 of 1 pair is separable". With one pair separable among
    several, "1 of 3 pairs are separable" now reads "1 of 3 pairs is
    separable", since the verb follows the separable count. Where the
    interval is refused, "1 of 1 resamples came back undefined" now reads
    "1 of 1 resample came back undefined".
  - The `ValueError` from `bradley_terry` for a missing item id. "item_id is
    missing on 1 of 1 comparisons" now reads "item_id is missing on 1 of 1
    comparison".
  - `PositionBias.summary()`, randomised design. "Position A won 100.0% of 1
    judgements" now reads "of 1 judgement". "1 pairs were also run in the
    reverse order" now reads "1 pair was also run in the reverse order".
    "1 judgements were ties and are left out of the rates above." now reads
    "1 judgement was a tie and is left out of the rates above."
  - `PositionBias.summary()`, both orders. "1 of 1 pairs were run in both
    orders" now reads "1 of 1 pair was run in both orders", and "1 of 2
    pairs were run in both orders" now reads "1 of 2 pairs was run in both
    orders", since the verb follows the pairs run both ways. "on 0.0% of 1
    pairs" now reads "on 0.0% of 1 pair", and "Of the 1 pairs it flipped
    on" now reads "Of the 1 pair it flipped on".
  - `LengthBias.summary()`. "(1 pairs)" now reads "(1 pair)", and "(1
    disagreements)" now reads "(1 disagreement)", with or without a fitted
    model. A length step that prints as 1, "1 characters of extra length
    multiplies" or "1 characters multiplies", now reads "1 character".
  - `PowerResult.summary()`. "you need roughly 1 paired comparisons" now
    reads "you need roughly 1 paired comparison", and "about 1 discordant
    pairs, and McNemar reads only those." now reads "about 1 discordant
    pair, and McNemar reads only that one." A difference that prints as 1,
    "is 1 points" or "a difference of 1 points", now reads "1 point".

  The `audit` compare, agreement, position, length and power findings carry
  these sentences word for word.

- **Breaking.** Compound modifiers are hyphenated in printed text.

  - `PowerResult.summary()`. "To detect a 5 point difference", "leaves at
    most a 5 point difference" and "To find a 5 point difference" now read
    "5-point", and the same holds for any figure. "the continuity
    corrected and exact forms" now reads "continuity-corrected", and
    "Pairing removes the item to item difficulty" now reads
    "item-to-item". The `audit` power finding carries these sentences.
  - The `audit` action under "Rater agreement holds up". "Keep the double
    graded sample" now reads "Keep the double-graded sample".
  - The `ValueError` from `detectable_effect` and `min_sample_size` when
    power does not exceed alpha. "A two sided test" now reads "A two-sided
    test".

- **Breaking.** `PositionBias.summary()` printed a rate, an interval and a
  verdict when nothing could be scored.

  - Randomised design. On three pairs judged once, each a tie, it printed
    "Each pair was judged once, so this reports the position-A win rate.
    Position A won nan% of 0 judgements (95% CI: nan% to nan%, exact
    binomial p=nan). The interval includes 50%, so the data cannot show
    that position moved the judge." and went on to the caveat about
    randomised order. It now reads "Each pair was judged once, so this
    would report the position-A win rate. Every judgement was a tie, so
    there is no rate to report and nothing here tests position."
  - Both orders. On two pairs run both ways, each with a tie on one side,
    and one pair judged once, it printed "2 of 3 pairs were run in both
    orders, so this reports the consistency rate. The judge named the same
    output under both orderings on nan% of 0 pairs (95% CI: nan% to nan%).
    It never flipped, so there is no direction to test and nothing here
    points at position." It now reads "2 of 3 pairs were run in both
    orders, so this would report the consistency rate. In every pair run
    both ways, the judge called a tie every time in at least one of the two
    orders, so no pair could be scored and there is no rate to report.
    Nothing here tests position."

  The randomised summary ended "3 judgements were ties and are left out of
  the rates above." and the both-orders one ended the same way with 2.
  There are no rates for the ties to be left out of, so that sentence is
  gone from both. The `audit` position finding on this data was an info
  finding titled "The data cannot show a position effect in the pairwise
  judgements". It is now a warning titled "Position bias is undefined on
  this data", and it carries the new summary.

- **Breaking.** In the both-orders design, `position_bias` formed each
  pair's couple, its first two judgements that are reverses, before looking
  at ties, and dropped the pair if either was a tie. A pair judged more than
  once in an order was dropped for a tied first couple even when a later
  couple had no tie, and the summary did not say so. Ties are now set aside
  first, so the pair is scored on its first two decisive judgements that are
  reverses. On two consistent pairs and a third judged x/y and y/x as ties
  and then x/y for x and y/x for y, it printed "The judge named the same
  output under both orderings on 100.0% of 2 pairs (95% CI: 34.2% to
  100.0%). It never flipped, so there is no direction to test and nothing
  here points at position." It now reads "The judge named the same output
  under both orderings on 66.7% of 3 pairs (95% CI: 20.8% to 93.9%). Of the
  1 pair it flipped on, 1 went to whichever output was shown first (100.0%,
  95% CI: 2.5% to 100.0%, exact binomial p=1.0000)." and goes on to say the
  data cannot show that the flips have a direction. `n_pairs_scored` goes
  from 2 to 3 and `n_decisive` from 0 to 1. A pair judged once in each
  order scores as before, since setting its ties aside leaves a couple
  exactly when neither judgement was a tie. The `audit` position finding
  carries the new figures.

- The `rater_agreement` docstring said that without an interval nothing in
  the result would name an outlier rater. Since 0.4.0 the summary lists
  alpha with each rater left out and names no rater either way, and the
  docstring now says so.

- The README said scipy computes McNemar's test. It is statsmodels. It also
  said the package builds fifteen intervals, while its own lists named
  seventeen. It now counts eighteen, with the interval on the human baseline
  among the eight pinned against a reference.

### Removed

- Nothing.

## [0.4.0] - 2026-09-11

Nearly everything in 0.4.0 changes what a
summary or a report prints. One rule is behind it. A result that does not
clear its threshold has failed to show something, and it has not shown the
opposite. Summaries that described such a result as if the opposite were
shown, and verdicts decided on a point estimate where an interval existed,
now say what the data did and did not show. Several `audit` findings change
severity on data you have already run. Each breaking entry says what it
was, what it is now and what to do about it. Every entry was checked by
running the same calls against 0.3.0 from PyPI and against the code
released as 0.4.0.

### Changed

- **Breaking.** `audit` reads rater agreement and judge agreement off the
  interval on alpha. An interval wholly above the threshold keeps "Rater
  agreement holds up" or "The judge tracks the humans", and one wholly below
  it keeps the "below the working threshold" title. An interval running both
  sides of the threshold, or no interval at all, is now a `warning` titled
  "The data cannot show that rater agreement clears the working threshold"
  or "The data cannot show that the judge clears the working threshold".
  0.3.0 decided on the point estimate. Ratings with alpha 0.730 and an
  interval of 0.466 to 0.933 came back `info` as "Rater agreement holds up",
  and so did any ratings audited with `n_boot=0`. Judge labels with alpha
  0.581 and an interval of 0.467 to 0.691 came back "Judge-human agreement
  is below the working threshold". Rerun any audit you have sent. A finding
  that moved from `info` to `warning` also changes the report's verdict.

- **Breaking.** Without an `effect_of_interest`, `audit` no longer sizes
  power on the margin it measured. 0.3.0 made the observed margin the effect
  at issue, as in "The effect at issue is 5.0 points, the margin this eval
  reports." Power computed on an observed effect is a monotone function of
  the p-value, so on a margin whose interval includes zero the finding came
  out `critical` almost every time and repeated the comparison. The finding
  now reports the design's reach, the smallest difference the eval could
  find at the configured power, and makes no claim about the margin. It is
  a `warning` titled "No effect of interest was stated, so this reports the
  eval's reach", because without a stated effect the audit does not know
  what size of difference matters. Its lead says "This reports what the
  design could find and makes no claim about the margin it measured." On 400
  paired items with a 5.0-point margin and an interval of 1.1% to 9.0%,
  0.3.0 opened the report with a `critical` power finding and the verdict
  said the conclusion did not hold. Two systems with a margin of exactly
  zero, which 0.3.0 skipped, get the same warning.

  With one system and no stated effect the check is still skipped, and its
  reason no longer offers the observed margin as a stand-in. It read
  "Nothing to size the eval against. Pass effect_of_interest in the config,
  or scores for two systems so the observed margin can stand in for it."
  and now reads "No effect of interest was stated and there is no comparison
  whose reach could be reported. Pass effect_of_interest in the config, or
  scores for two systems."

  An audit of two pass-rate systems with no stated effect now always
  carries this warning, so its report never comes back with no warnings.
  Set `effect_of_interest` to the difference the decision turns on.

- **Breaking.** With an `effect_of_interest` stated, `audit` puts a power
  finding at `info` in two cases where 0.3.0 made it `critical`, because the
  margin's interval already answers the question power asks.

  - The margin's interval clears zero. The finding is titled "The margin is
    established, and a tighter estimate would take more items". 0.3.0
    titled it "This eval could not have detected the effect at issue".
  - The margin's interval includes zero and stops short of the stated
    effect in both directions. The finding is titled "The interval on the
    margin rules out the effect at issue".

  Rerun any audit whose report carried a power finding.

- **Breaking.** With an `effect_of_interest` stated, `audit` rewords the
  power finding on a margin whose interval includes zero. Its title is now
  "This eval had under 80% power for the effect at issue", with the
  percentage taken from `power`, because a design
  short of that power can still find the effect, only less often. Its action
  no longer says "No conclusion about an effect this size can be drawn from
  this data, in either direction. A null result here says the eval was too
  small and says nothing about the systems." It reads the margin's interval
  one side at a time and says one of three things. Either "The interval on
  the margin runs past an effect this size in both directions, so the data
  cannot show an effect this size and cannot rule one out.", or "The
  interval on the margin rules out old ahead by this much, and it cannot
  rule out new ahead by this much." with your system names, or for a single
  system "No margin was measured here, so there is no interval to read
  against an effect this size." Anything matching on the old title or action
  will stop matching.

- **Breaking.** `AuditReport.summary()` rewords its verdict, which is the
  first line of every report.

  - With critical findings, "the conclusion this data is being asked to
    support does not hold as stated." is now "this data cannot support the
    conclusion as stated. That does not mean the conclusion is wrong."
  - With warnings and no criticals, "The result stands and the design
    weakens it, so report it with what the warning say attached." is now
    "The checks that ran did not find a problem that leaves the conclusion
    unsupported. That does not mean the eval is sound. Report the result
    with what the warning says attached."
  - With neither, "All 4 checks that ran came back clean, so the eval holds
    up on everything this report could test." is now "The 3 checks that ran
    did not find a problem in what they could test. That does not mean the
    eval is sound." The number changed too. 0.3.0 counted findings, and the
    score check gives one finding per system, so two systems made three
    checks read as four. A single check reads "The one check that ran", and
    a report where nothing could run reads "No check could run, so this
    report has tested nothing."

  Anything matching on the old verdicts will stop matching. The severity
  counts are unchanged by this entry.

- **Breaking.** `audit` rewords several titles and actions.

  - "No position effect in the pairwise judgements" is now "The data cannot
    show a position effect in the pairwise judgements". Its action opens
    "The data has not cleared the judge of position bias." where it opened
    "Nothing to do here."
  - "No length effect in the judge's choices" is now "The data cannot show
    a length effect in the judge's choices". Its action "Nothing to do
    here." is now "The data has not cleared the judge of rewarding length."
  - An alpha that does not exist is titled "Rater agreement is undefined on
    this data" or "Judge-human agreement is undefined on this data", and the
    lead ends "and this data gives no alpha to hold against it." 0.3.0
    titled it "Rater agreement is below the working threshold" or
    "Judge-human agreement is below the working threshold", and said the
    grades "reproduce less well than the 0.667".
  - The action on a margin that clears zero said "The lower bound is the
    size of the win the data actually supports." When the second system
    leads, the lower bound is the far end of the interval. It now says "The
    end of the interval nearer zero is the smallest margin this data
    supports."
  - The length lead "Two models run here and they point opposite ways." now
    also needs the preference fit's interval to clear zero. 0.3.0 printed it
    off the sign of a preference coefficient whose interval ran over zero,
    and said the judge "picks the longer answer more often" beside an odds
    ratio of 0.94 to 1.40. Such data now gets the plain lead for the
    direction the finding reports.

- **Breaking.** Module summaries put every result that falls short of its
  threshold in one form, "so the data cannot show that" followed by "That
  does not mean".

  - `ComparisonResult.summary()`. "The interval crosses zero, so the data
    cannot confirm that either system is better." is now "The interval
    includes zero, so the data cannot show that either system is better.
    That does not mean the two are level."
  - `PositionBias.summary()`, randomised design. "The interval covers 50%,
    so the data cannot show that position moved the judge." is now "The
    interval includes 50%, so the data cannot show that position moved the
    judge. That does not mean the judge ignores position."
  - `PositionBias.summary()`, both orders. "The flips split evenly across
    the two positions, so this is an unsteady judge rather than a
    position-biased one." is now "That share is not clear of 50% at this
    many flips, so the data cannot show that the flips have a direction.
    That does not mean the judge is free of position bias." 0.3.0 printed
    the old sentence at 7 flips of 9 toward the answer shown first.
  - `LengthBias.summary()`. "The interval covers no effect, so the data
    cannot show that length moved the judge." is now "The interval includes
    an odds ratio of 1, so the data cannot show that length moved the
    judge. That does not mean length plays no part in its choices." For the
    disagreement fit, "That interval covers no effect, so the judge does
    not depart from the humans in the direction of length." is now "That
    interval includes an odds ratio of 1, so the data cannot show that the
    judge breaks with the humans toward longer or shorter answers. That does
    not mean it follows them on length."
  - `AgreementResult.summary()`. "so the data cannot distinguish the raters"
    is now "so the data cannot show that any one rater is pulling alpha
    down" where every leave-one-out alpha is undefined. Where there are
    leave-one-out figures the summary no longer judges the raters at all,
    as the entry on rater dropout below says.
  - `JudgeValidation.summary()`. "the data cannot single out a slice" is now
    "the data cannot show that the judge does worse on any one slice".
    Where the intervals overlap it adds "That does not mean it does equally
    well on all of them."

  Anything matching on the old sentences will stop matching.

- **Breaking.** `AgreementResult.summary()` and `JudgeValidation.summary()`
  name one of Krippendorff's bands only when the whole interval sits in it.
  0.3.0 named the band from the point estimate, with "That is at or above
  0.800, the conventional bar for treating coded data as reliable.", "That
  sits between 0.667 and 0.800, which supports tentative conclusions and no
  firm ones." and "That is below 0.667, the conventional floor for drawing
  any conclusion from coded data." These now read "The whole interval sits
  above 0.800", "The whole interval sits between 0.667 and 0.800" and "The
  whole interval sits below 0.667". An interval running over 0.667 reads
  "The interval runs both sides of 0.667, the conventional floor for drawing
  any conclusion from coded data, so the data cannot show that rater
  agreement clears it. That does not mean it falls short of it." In
  `JudgeValidation` the subject is "the judge's agreement with the humans".
  An interval that clears 0.667 and runs over 0.800 gets the same form at
  0.800, and a summary with no interval names no band. Judge labels with
  alpha 0.801 and an interval of 0.601 to 0.951 printed "That is at or
  above 0.800" in 0.3.0. Anything matching on the old sentences will stop
  matching.

- **Breaking.** `AgreementResult.summary()` no longer names a rater. 0.3.0
  named one when dropping them raised alpha by more than half the width of
  the interval on alpha. That compares the shift with the sampling error on
  alpha, and the shift has a sampling error of its own that can be much
  larger. Across simulated evals with three raters who differed only by
  chance, the rule named a rater in 4.2% of 500 when everyone graded every
  item. When the third rater graded a fifth of the items it named one in
  32.0% of 500, always one of the two who graded everything. In one of those
  evals 0.3.0 printed "Dropping r2 raises alpha to 0.878, a shift of 0.326
  against a sampling error of 0.200." about a rater who graded all 60 items.
  The same rule caught a rater wrong three times as often as the others in
  72.4% of 500.

  The summary now lists alpha with each rater left out, as in "Leaving one
  rater out at a time gives alpha of 0.878 without r2 (+0.326), 0.524
  without r3 (-0.028), and 0.483 without r1 (-0.069).", and says "The
  package does not judge whether any of these shifts is larger than noise,
  so it names no rater. A rater near the top of this list is a lead to check
  rather than a finding." It lists five raters at most and points to
  `rater_dropout` for the rest. `top_dropout_rater` always returns None.
  `dropout_is_distinguishable` still computes the old rule, its docstring
  says why the rule was withdrawn, and nothing in the package reads it.

  The `audit` agreement finding carries the new sentence. Its severity never
  came from this rule, so no finding changes severity. If you acted on a
  rater a summary named, check that rater by hand.

- **Breaking.** `PositionBias` puts the Clopper-Pearson interval, the exact
  binomial interval, on the rate it tests against a half, in both designs,
  and decides on it. The exact binomial p-value printed beside it comes from
  the same test, so the two cannot disagree about 50%. 0.3.0 used a Wilson
  interval in the randomised design. Wilson and the exact test disagree at
  50% in 188 of 20,300 (n, k) cells up to 200 judgements, and in every one
  the Wilson interval clears 50% while the p-value does not. At 11 of 14 in
  the randomised design 0.3.0 printed "(95% CI: 52.4% to 92.4%, exact
  binomial p=0.0574)" and then "The interval clears 50%, so the judge
  favours whichever output it sees first." It now prints "(95% CI: 49.2% to
  95.3%, exact binomial p=0.0574)" and "The interval includes 50%, so the
  data cannot show that position moved the judge." Every randomised interval
  moves, and a randomised verdict flips wherever the two used to disagree.

  In the both-orders design 0.3.0 printed the share of flips with a bare
  p-value, "(77.8%, exact binomial p=0.1797).", and decided on that p-value.
  It now prints "(77.8%, 95% CI: 40.0% to 97.2%, exact binomial p=0.1797)."
  and decides on the interval, which gives the same answer as the p-value in
  every case. The consistency rate has no test beside it and keeps its
  Wilson interval. Rerun any position check near the line.

### Added

- `BTResult.n_missing_item_ids`, the number of comparisons with no item id.
  It is the last field of the dataclass and defaults to 0, so building a
  `BTResult` by position with 0.3.0's fields still works. `to_elo` carries
  it across.
- `PositionBias.position_a_ci_low` and `PositionBias.position_a_ci_high`,
  the Clopper-Pearson interval on `position_a_rate`. In the randomised
  design they
  equal `ci_low` and `ci_high`. They are the last two fields and default to
  NaN, so building a `PositionBias` by position with 0.3.0's fields still
  works. A both-orders result built that way has no interval, so its
  `has_position_effect` is False.

### Fixed

- **Breaking.** `KappaResult.summary()` said "Krippendorff's alpha does not
  have that problem and handles missing data, so prefer rater_agreement for
  anything you report." Alpha has the problem too. Two raters who agree on
  90 of 100 items score kappa 0.444 and alpha 0.447 when one category takes
  90% of the ratings, and 0.800 and 0.801 when both are used equally often.
  It now says "Krippendorff's alpha moves the same way, because it also
  corrects for chance using how often each category is used." and gives
  missing ratings, more than two raters and ordered scales as the reasons to
  prefer `rater_agreement`. The `cohens_kappa` docstring made the same claim
  and now quotes the four figures.

- **Breaking.** `ScoreCI.summary()` told the reader to "treat differences
  smaller than that as unresolved." A paired comparison resolves
  differences far smaller than either score's own interval. The sentence
  now reads "To compare this score with another, read the interval on the
  difference, which compare_paired and compare_independent report. Two
  score intervals that overlap do not show the systems are level." The
  `scores` module docstring made the same claim and no longer does.

- **Breaking.** `PowerResult.summary()` from `detectable_effect` said
  "anything smaller was out of reach before the first item was graded". A
  difference below the reach can still reach significance, only less often.
  It now says "A smaller difference could still reach significance here,
  with a chance below 80%." Where no difference reaches the requested power,
  "This eval could not have found anything, whatever the two systems really
  do." and, for independent samples, "and this eval could not have found
  anything." are now "A null result from this eval says little about the
  systems." The `detectable_effect` docstring said "An eval could not have
  found anything smaller" and now says "No smaller difference reaches the
  requested power".

- **Breaking.** `JudgeValidation.summary()` on a single item said "Every
  label that could be compared was identical" whatever the labels were,
  beside a plain accuracy of 0.0% when they differed, and counted "1 items".
  It now reads "(nominal, 1 item). One item cannot carry a reliability
  estimate, so there is no number to report and no interval around it." The
  count of items set aside reads "1 item was set aside" where it read "1
  items were set aside".

- **Breaking.** `BTResult.summary()` under `resample="comparisons"` said
  "these 240 comparisons share 239 items" when one comparison had no item
  id and no two shared anything. Sharing is now counted among the
  comparisons that carry an id. When none share, the sentence is left out.
  When some share and ids are missing, it reads "the 239 comparisons that
  carry an item id share 26 items".

- The README example and the prose under it show the new wording.

### Removed

- Nothing.

### Known limitations

This rule is unchanged since 0.3.0 and is not fixed in this release. The
figures come from simulations run against 0.3.0 and against the code released
as 0.4.0, which give the same results.

- `JudgeValidation` names a slice, and `audit` raises a critical finding on
  it, only when the slice's own interval sits wholly below the interval on
  the overall figure. That reads a difference off two separate intervals
  instead of an interval on the difference, and it is conservative. With
  five slices of 60 items that differ only by chance, it named a slice in
  0.5% of 200 simulated evals. It misses real differences. A slice where the
  judge flipped 25% of the labels, against 10% in the other four, was named
  in 32.5% of 200. When the summary says the data cannot show that the
  judge does worse on any one slice, this rule is what did not show it.

## [0.3.0] - 2026-09-10

0.3.0 changes what `bradley_terry` reports on data you have already run, and
it turns several calls that used to return numbers into errors. Each
breaking entry says what it was, what it is now and what to do about it.

### Changed

- **Breaking.** `bradley_terry` reads separability off the interval on the
  gap between two ratings. Before, a pair was separable when its two rating
  intervals did not overlap. Now a pair is separable when the percentile
  interval on the difference between the two ratings excludes zero. Two
  rating intervals can overlap while the gap between them is well measured,
  because both ratings carry the error of the field average they are
  measured against and that error cancels in the gap. So the old test
  undercounted the pairs the data orders, and the pairs it left out were
  never shown to be unordered. There is no option to bring the old rule
  back. `n_separable` and `separable_pairs` can change on data you have
  already run. On the README example they go from 5 of 15 pairs to 7. On
  twelve simulated leaderboards where every item carried one comparison,
  the count went up on five and stayed the same on seven. Nothing changes
  in your code. Rerun, and replace any separability count you have
  published.

- **Breaking.** `separable_pairs` has two new columns, `ci_low` and
  `ci_high`, the interval on `difference`. They sit between `difference` and
  `p_a_beats_b`, so code that reads columns by position will read the wrong
  ones. Code that selects columns by name is unaffected.

- **Breaking.** `bradley_terry` resamples items by default. Before, the
  bootstrap drew single comparisons, which treats judgements of the same
  prompt as independent. Now it draws item ids with replacement and takes
  every comparison made on each drawn item.

  Where every item carries one comparison the default draws the same
  resamples from the same seed as 0.2.1, and the ratings, their intervals
  and the win matrix come out identical. Separability can still change,
  for the reason in the entry above.

  Where items carry several comparisons the intervals widen and fewer pairs
  may separate. On a simulated board of 60 items with 20 comparisons each,
  the rating intervals came out 1.1 to 1.5 times as wide as 0.2.1's. On
  simulated data shaped like MT-Bench's human judgements, the rating
  intervals 0.2.1 reported covered 88% of the time at a nominal 95% once
  prompts shifted model strength by a spread of 0.5 on the log-odds scale,
  and 80% at a spread of 1.0. `examples/pairwise_cluster_study.py` has the
  table for 0.3.0.

  To get the ratings and rating intervals an earlier version gave on the
  same data and seed, pass `resample="comparisons"`. They come out
  identical to 0.2.1's. `separable_pairs`, `n_separable` and the summary
  follow the 0.3.0 rules, so those can differ.

- **Breaking.** `bradley_terry` raises `ValueError` in two cases that 0.2.1
  accepted. Both apply only when `n_boot` is above zero and `resample` is
  left at its default of `"items"`.

  - Some row has no `item_id`. The item bootstrap has to know which item
    each comparison belongs to.
  - Every row has the same `item_id`, an empty string included. With one
    item, every resample is the full data and every interval would have
    width zero.

  This is the change most likely to break a working script, so here is what
  to do. Earlier versions required `item_id` and read it for nothing but a
  count, so a constant, a blank or the row number got past the check and
  changed nothing. Look at what yours holds.

  - It names the prompt each comparison was made on. Fill in any gaps and
    change nothing else. Your intervals now account for comparisons sharing
    a prompt, which is the reason for the change.
  - It is the row number, or anything else unique per row. Nothing raises,
    and the ratings and their intervals come out as they did in 0.2.1.
  - It is a constant or a blank. Record the prompt if you can. If you
    cannot, pass `resample="comparisons"` to keep the intervals you had.
    They come out identical to 0.2.1's on the same seed. They treat every
    judgement as independent and run narrow wherever prompts carry several.
    The summary says so when the column holds a constant or an empty
    string. It says nothing when every `item_id` is missing, since then
    nothing records which comparisons share a prompt.

  With `n_boot=0` no resampling happens and any `item_id` is accepted.

- **Breaking.** `score_ci(method="t")` raises `ValueError` on three kinds of
  input it used to return numbers for. What to do depends on the input.

  - 0/1 data, including all passes, all fails and a single pass or fail.
    The interval could run past 100%, as 49 passes in 50 did at 94.0% to
    102.0%, come back with width zero on all passes or all fails, or come
    back as NaN on a single pass. Use `method="wilson"`, which
    `method="auto"` already picks for 0/1 data and which works on a single
    item.
  - A single score that is not 0 or 1. It came back as NaN bounds behind two
    RuntimeWarnings. One score has no spread, and the bootstrap returns
    width zero on it too. Score more items.
  - Continuous scores that are all the same. The interval came back with
    width zero, which claims the observations fixed the mean exactly. Check
    that the scorer is not returning a constant.

- **Breaking.** `score_ci(method="wilson")` raises `ValueError` on scores
  that are not 0 or 1. Wilson counts passes, and on other scores it took the
  count by truncating the sum of the scores. Ten scores of 0.99 printed a
  mean of 0.990 beside an interval of 0.596 to 0.982. For scores that vary,
  use `method="bootstrap"`, the interval on a mean, which `method="auto"`
  already picks. Scores that are all the same, like that example, get width
  zero from the bootstrap too, and 0.3.0 does not refuse that.

- **Breaking.** `score_ci`, `compare_paired` and `compare_independent`
  raise `ValueError` for a confidence level that is not strictly between 0
  and 1, with the message `confidence must be in (0, 1), got ...` that
  `bradley_terry`, `rater_agreement`, `judge_validation` and `audit` already
  used. Before, what came back at `confidence=1.5` depended on the method.
  The bootstrap in all three raised from inside numpy. Wilson and both t
  intervals returned NaN bounds. The two score intervals returned bounds
  clipped to -100% and 100%. The signed-rank interval in `compare_paired`
  returned an ordinary-looking interval under a "150% CI" label, which is
  the case nothing would have flagged. Pass a level strictly between 0 and
  1.

- **Breaking.** Several summary strings are reworded, so any test or
  pipeline that matches on them will fail.

  - `BTResult.summary()` defines separable as "the interval on the gap
    between the two ratings excludes zero". For pairs that do not separate
    it says the data does not establish an order for them, that this does
    not mean the models are level, and that more comparisons could separate
    them. The phrases "meaning their intervals do not overlap", "cannot be
    ordered", "an order the data does not carry" and "a ranking of noise"
    are gone.
  - `BTResult.summary()` adds a sentence when `resample="comparisons"` was
    used on data where items carry several comparisons.
  - `AgreementResult.summary()` for a scale nobody varied now reads "This
    comes from a scale nobody varied. It is not perfect agreement." where it
    read "That is not perfect agreement, it is a scale nobody varied."
  - `JudgeValidation.summary()` for a rubric with one label now reads "This
    comes from a rubric with one label in it. It is not perfect agreement."
    where it read "That is not perfect agreement, it is a rubric with one
    label in it."

- The Development Status classifier moved from Alpha to Beta.

### Added

- `bradley_terry(..., resample="items")`, with `"comparisons"` as the other
  choice.
- `BTResult.pairs`, one row per pair of models with the gap, the interval on
  the gap and a `separable` column. `separable_pairs` is its separable rows.
- `BTResult.resample`, recording which unit the bootstrap drew. It and
  `pairs` are the last two fields of the dataclass, so building a
  `BTResult` by position with 0.2.1's fields still works.
- `to_elo` stretches the gap intervals with the gaps and carries `pairs` and
  `resample` across.
- `examples/pairwise_cluster_study.py`, in the source distribution, which
  measures how narrow the comparison bootstrap runs on MT-Bench-shaped data.

### Fixed

- The `scores` module docstring said the interval at n=50 is roughly plus or
  minus 10 points. It is about 10 at an 85% pass rate and about 13 at 50%.
- The README said every interval in the package is tested by simulation.
  Several were not. It now says which intervals are tested by simulation,
  which are checked against a reference implementation instead, and which
  one is checked by neither.
- The README said `audit` runs five checks. It runs seven, drawn from five
  modules.

### Removed

- `AUDIT.md`, an internal review of the package, is no longer tracked, so
  it is not in the source distribution.

## [0.2.1] - 2026-09-08

Reconstructed after the fact. The published files match commit `809a650`.

### Changed

- `__version__` is read from the installed package metadata. 0.0.1 and
  0.2.0 both reported `__version__` as 0.1.0, because a literal in
  `__init__.py` had drifted from `pyproject.toml`.

### Added

- `AUDIT.md`, an internal review of the package, in the source
  distribution.

### Fixed

- **Breaking.** The length-bias check read every coefficient as a
  preference for long answers. In 0.2.0 a judge that preferred shorter
  answers got the `audit` title "The judge is pulled by how long the answer
  is", and `LengthBias.summary()` printed "A positive coefficient here is
  not bias on its own" beside a negative coefficient. The `audit` finding
  now takes its title, lead, action and verdict from the fit that decides,
  with its own lead for when the two fits point opposite ways, and
  `LengthBias.summary()` has its own sentence for a negative coefficient.
  Anything matching on the old title or sentence will stop matching.

### Removed

- Nothing.

## [0.2.0] - 2026-09-07

Reconstructed after the fact. The wheel matches commit `242e354`. It was
uploaded twelve seconds before that commit was made, so it was built from
the working tree the commit then recorded.

### Changed

- The project URLs point at github.com/mokayahezron/evalaudit. 0.1.0 pointed
  at github.com/ondibahezron-glitch/evalaudit.
- `choix` is a development dependency on Python 3.10 and later, used to
  check the Bradley-Terry fit.

### Added

- The `pairwise` module, with `bradley_terry`, `to_elo` and `BTResult`.
  Ratings come with bootstrap intervals and a count of separable pairs.
  Models that fall into groups that never met, and models that never lost
  or never won, get no ratings and a summary naming them. Ties are split or
  dropped, and `ties="davidson"` is refused by name.
- The README code blocks are run by the test suite and checked against the
  output they show.

### Fixed

- Nothing.

### Removed

- Nothing.

## [0.1.0] - 2026-09-07

Reconstructed after the fact. The wheel matches commit `c1230f1`.

### Changed

- Nothing.

### Added

- `compare_paired` and `compare_independent`. McNemar with Tango's score
  interval for paired binary data, the paired bootstrap, and the signed-rank
  test with the Hodges-Lehmann interval. The score interval, the bootstrap
  and Welch's t for independent samples.
- `rater_agreement`, Krippendorff's alpha with a bootstrap interval, an item
  disagreement table and a rater dropout table. `cohens_kappa` and
  `fleiss_kappa`.
- `judge_validation`, `position_bias` and `length_bias`.
- `detectable_effect` and `min_sample_size`.
- `audit`, which runs every check the supplied data supports and ranks the
  findings by severity.
- The result types are exported from the package, `ScoreCI` among them.

### Fixed

- Nothing.

### Removed

- Nothing.

## [0.0.1] - 2026-09-04

Reconstructed after the fact. The wheel's package files match commits
`aa8ad97`, `8a4cab0` and `b090c66`, which do not differ in them. Its version
number first appears in `pyproject.toml` at `b090c66`, committed about an
hour after the upload. It reported `__version__` as 0.1.0.

### Changed

- Nothing.

### Added

- `score_ci`, with Wilson, bootstrap and Student-t intervals, and a default
  that picks Wilson for 0/1 data and the bootstrap otherwise.

### Fixed

- Nothing.

### Removed

- Nothing.

[0.7.0]: https://github.com/mokayahezron/evalaudit/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/mokayahezron/evalaudit/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/mokayahezron/evalaudit/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/mokayahezron/evalaudit/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/mokayahezron/evalaudit/compare/809a650...v0.3.0
[0.2.1]: https://github.com/mokayahezron/evalaudit/compare/242e354...809a650
[0.2.0]: https://github.com/mokayahezron/evalaudit/compare/c1230f1...242e354
[0.1.0]: https://github.com/mokayahezron/evalaudit/compare/b090c66...c1230f1
[0.0.1]: https://github.com/mokayahezron/evalaudit/tree/b090c66
