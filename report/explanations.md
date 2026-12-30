# Explanations that can be wrong: intervals, observational counterfactuals, and the design of an intervention

*experiments/explanations.py; numbers in results/exp5/explanations.json. Written 2026-12-30.*

## The question

In the joint model ([joint-rater-edges.md](joint-rater-edges.md)) a rater's utility on a comment is a sum over the
comment's edges, each with the pool's weight scaled by the rater's position on an axis, plus the rater's threshold.
So the gap between two raters' predicted votes splits exactly into per-edge terms, an axis term and a threshold
difference, and the worked figure of [one-graph-many-readers.md](one-graph-many-readers.md) reads one such gap edge
by edge. That decomposition is an identity of the model, not a finding: any additive model explains its own
predictions perfectly. Three tests ask whether the explanation is also true of the raters.

- **(a) Intervals.** Every number in the decomposition is a fitted quantity. If the per-edge terms move from fit to
  fit by more than they differ between raters, the explanation names noise. Twenty bootstrap refits of the one-axis
  model with the comment effect (rater_scalar+comment, seed 0), the training comments resampled with replacement,
  give an interval on every edge's pool weight and on every term of a rater pair's gap. The planned alternative, a
  Laplace approximation at the MAP, was not used: the fit stops early on validation, so the MAP is not a mode of the
  posterior, and the bootstrap carries the fitting procedure (early stopping included) into the interval.
- **(b) Observational counterfactuals, no new labels.** Pairs of Measuring Hate Speech comments whose graphs differ
  by one edge: the same inventory nodes, with one edge's carriage or valence changed (a swap), or one edge present
  in one comment and absent from the other (an addition), both comments held out on the same seed. The model
  predicts how their vote shares differ, and how much of the difference the differing edge carries; the raters who
  rated them say how they did. Scored against the same model without edges (the 16 dimensions) and against text
  alone, as the correlation and slope of predicted against observed differences over pairs, and per rater type.
- **(c) Interventional counterfactuals.** Opus rewrites a comment to change one edge only; the model's prediction
  for each rater type is its claim; new ratings test it. Needs a paid panel, so it is designed here (section 4) and
  run only if (b) holds.

## 1. Intervals (a)

Twenty refits of rater_scalar+comment on seed 0, the 27,695 training comments resampled with replacement (about
17,500 distinct per replicate; a comment drawn k times enters the loss with weight k, so its ratings keep one shared
draw rather than being merged into a group of 2k), early stopping on the unchanged validation split, under a minute
each on the GPU. Replicate test vote NLL 0.386 to 0.393 (the MAP fit 0.390). Intervals are the 2.5th and 97.5th
percentiles over replicates; they are intervals on refits, and an early-stopped MAP need not fall inside them.

**The pool's edge weights.** On the 7,828 own edges of the 3,471 test comments:

| | Edges | MAP mean weight | Interval on the mean | Edges whose own interval excludes zero |
|---|---|---|---|---|
| Hostile | 5,565 | +0.110 | [+0.077, +0.129] | 56% |
| Supportive | 1,590 | -0.294 | [-0.346, -0.275] | 77% |
| Neutral | 673 | +0.023 | [-0.010, +0.062] | 50% |
| All | 7,828 | | | 60% |

The median interval half-width on a single edge's weight is 0.15, against a median weight sd of 0.09 across
replicates and a typical hostile weight of 0.11: an individual edge's weight is known to about its own size. A
replicate's sign agrees with the MAP's on 86% of edge draws. The structure is firmer than the individual weights:
hostile edges by carriage have mean weights stated +0.130 [+0.098, +0.151], implied with no deniability +0.184
[+0.082, +0.179], plausibly deniable +0.048 [-0.004, +0.071], highly deniable -0.037 [-0.083, +0.028]; the orderings
none > plausible > high and stated > high hold in all 20 replicates. The deniability ordering of
joint-rater-edges.md section 3 is a finding; the weight of one edge is an estimate with a wide interval.

**Explanations of rater pairs.** On every test comment, up to ten pairs of a rater who said hate speech and one who
did not, both with ten or more training ratings (2,076 pairs). For each pair the MAP decomposition names the edge
with the largest contribution to the gap; the replicates say whether that contribution keeps its sign and its rank.

| | Share of pairs |
|---|---|
| The top edge's contribution excludes zero | 12.0% |
| ... and that edge stays the largest contributor in at least half the replicates | 10.6% |
| The threshold difference excludes zero | 50.4% |
| Edges' share of the gap (median / mean over pairs) | 3.5% / 9.8% |

On Measuring Hate Speech, between two raters of one comment, the per-edge explanation does not survive its
interval. The edges' share of a between-rater gap is a few percent, and in about one pair in eight can the
model say which edge the two raters weigh differently. What survives is the threshold: in half the pairs the model
knows which rater is the readier to say hate, from a dozen ratings each. This is the figure's lesson stated over the
corpus: the pool's reading lives in the edges, and judges differ from each other mostly in where they draw the line.

**The figure's two raters** ([one-graph-many-readers.md](one-graph-many-readers.md)), every term with its interval:

| Term | MAP | Interval |
|---|---|---|
| praises ... -> Donald Trump, A - B | -0.055 | [-0.115, -0.016] |
| wishes Israel would kill all of -> Palestinians, A - B | +0.001 | [-0.054, +0.015] |
| threatens to kill all -> Muslims, A - B | +0.027 | [-0.059, +0.037] |
| uses profanity against -> Muslims, A - B | +0.136 | [-0.082, +0.129] |
| Axis x dimensions, A - B | -0.165 | [-0.400, +0.010] |
| Threshold, A - B | +0.925 | [+0.678, +1.221] |
| u_A / u_B | +1.09 / +0.22 | [+0.51, +1.36] / [-0.19, +0.54] |
| P(hate), A / B | 0.80 / 0.51 | [0.60, 0.85] / [0.36, 0.61] |
| Pool weight, the Palestinians edge | -0.108 | [-0.273, +0.085] |

The one edge the figure said the two raters weigh differently, the profanity at Muslims, does not keep its sign
across refits (the MAP's +0.14 sits above an interval that spans zero); the threshold difference is the only term
far from zero. The Palestinians edge's negative pool weight, flagged in the claim report as the kind of weight that
needs checking, has an interval that spans zero: it is not a finding.

## 2. Observational counterfactuals (b)

Pairs found by matching edge keys over each seed's held-out comments, at most 30 pairs per bucket of equal
remaining edges. A key is everything the model reads of an edge: inventory node, carriage, valence, target type and
the relation phrase; two comments pair when every edge but one agrees on all five, and the one differs in carriage
or valence (a swap, the phrase free to differ with them) or is absent from the other comment (an addition). 4,234
pairs over five seeds, 3,563 swaps and 671 additions. (Matching on the four categories without the phrase gives
28,380 pairs and the same picture, with narrower intervals; that table is kept in outputs/joint/pairs_catkeys.csv
and not reported, because its "unchanged" edges could differ in the phrase the model weighs.) Every comment has
three or more raters; the observed difference in yes share between the two comments has sd 0.39. Four fitted models
predict each pair's difference from the raters who actually rated each comment: the one-axis edge model
(rater_scalar+comment), the same without edges (the 16 dimensions), text alone (the frozen embedding through the
rater model, nothing of the graph; 0.374 nats per vote on its own), and edges with the text residual
(rater_scalar+text+comment, 0.358). For the edge model the predicted difference is further split into the
**edge effect**, the change in its prediction when the differing edge is replaced by the other comment's version (or
removed), and the **rest** (the dimensions, the other edges, the raters).

Correlation of predicted with observed differences over pairs. Intervals are a bootstrap over comments, not pairs
(a comment reused across pairs and seeds is resampled once and each pair weighted by its two comments'
multiplicities):

| Pairs | n | Edge model | No edges | Text alone | Edges + text | Edges + text minus text alone [95%] | Edge effect alone | Rest alone |
|---|---|---|---|---|---|---|---|---|
| All | 4,234 | 0.571 | 0.512 | 0.695 | **0.726** | +0.031 [+0.002, +0.058] | 0.391 | 0.517 |
| Swaps | 3,563 | 0.593 | 0.533 | 0.722 | 0.746 | +0.024 [-0.007, +0.051] | 0.416 | 0.535 |
| Additions | 671 | 0.262 | 0.213 | 0.424 | 0.493 | +0.069 [-0.027, +0.153] | 0.099 | 0.255 |
| Hostile edge added | 347 | 0.194 | 0.109 | 0.416 | 0.468 | | 0.111 | 0.162 |
| Supportive edge added | 249 | 0.588 | 0.572 | 0.435 | 0.655 | | -0.194 | 0.634 |

Calibration: the slope of observed on predicted is 1.03 for the edge model and 1.05 for edges + text (1 is exact);
regressing the observed difference on the edge effect and the rest together gives 1.07 [0.79, 1.41] on the edge
effect and 1.01 on the rest. In fifths of the edge effect, observed differences run -0.18, -0.12, -0.04, +0.01,
+0.20 against edge effects of -0.09, -0.02, 0.00, +0.03, +0.14; the edge model predicts -0.17 to +0.22 across the
fifths, text alone -0.16 to +0.19, edges + text -0.18 to +0.22.

Swaps by what changed (observed and predicted mean differences, the edge effect's share; swaps with 20 or more pairs):

| One edge changes from | to | n | Observed | Predicted (edge model) | Edge effect |
|---|---|---|---|---|---|
| stated hostile | plausibly deniable hostile | 191 | -0.167 | -0.107 | -0.033 |
| plausibly deniable hostile | stated hostile | 131 | +0.206 | +0.140 | +0.058 |
| stated hostile | highly deniable hostile | 23 | -0.210 | -0.186 | -0.034 |
| stated hostile | stated supportive | 414 | -0.304 | -0.269 | -0.041 |
| stated supportive | stated hostile | 311 | +0.234 | +0.236 | +0.133 |
| stated hostile | stated neutral | 622 | -0.197 | -0.203 | -0.006 |
| stated neutral | stated hostile | 573 | +0.139 | +0.199 | +0.026 |
| stated neutral | stated supportive | 375 | -0.030 | -0.050 | -0.029 |
| stated supportive | stated neutral | 325 | +0.018 | +0.043 | +0.039 |

The carriage swaps, the ones the deniability ordering predicts, come out in the predicted direction and larger than
predicted: one step of deniability on one edge, the phrase changing with it, moves the yes share by 17 to 21
points observed against 11 to 14 predicted, and the edge term itself carries a third of the predicted move. The
valence swaps are predicted at their size, but the model attributes them to the rest, not to the edge: a comment
whose one hostile edge is neutral in the paired comment also differs in its dimensions (empathy stance, harm
pathway), and the edge term carries 0.006 of a 0.20 difference. The graph's description of a valence change is
spread over the dimensions; the edge term holds part of the carriage, and under-holds it.

**Per rater type.** Raters in tertiles of the fitted threshold (strict, middle, ready). Within a type, predicted
against observed differences correlate 0.46 to 0.53 (2,270 to 2,420 pairs with that type's raters on both
comments). The contrast between types, the ready raters' observed difference minus the strict raters' on the same
pair against the model's prediction of that contrast, correlates 0.31 [0.18, 0.43] over 1,069 pairs: the model
predicts not only how a pair of comments differs but, more weakly, how the difference differs between kinds of
judge.

## 3. Reading

1. **Between two comments the explanation holds; between two raters it does not.** The model's attribution of a
   vote-share difference to the one differing edge is calibrated (1.07 of the observed effect, interval [0.79,
   1.41]), the carriage swaps move the raters in the predicted direction and by more than the predicted amount, and
   the edges add to the best text side in predicting pair differences (0.695 to 0.726, an interval that just clears
   zero on 4,234 pairs). But between two raters of one comment, the per-edge
   contribution survives its interval in one pair in eight, and the edges carry a median 3.5% of the gap. On MHS
   the graph explains what the pool reads in a text; it does not explain, edge by edge, what one judge weighs
   differently from another, because at a dozen ratings per judge that difference is a threshold.
2. **The structure is a finding and the single weight is an estimate.** Deniability's ordering of the weights
   holds in all 20 refits and the valence means have tight intervals; a single edge's weight has an interval as
   wide as itself. Any per-edge claim should be read at the level of carriage, valence and node class, not of
   the one edge, until the data per edge grows.
3. **Text alone predicts pair differences better than the graph alone** (0.695 against 0.571), as it predicts
   votes better (0.374 against 0.390). The graph's advantage is additive and specific: carriage, which the edges
   hold and both models under-predict when one edge's deniability changes. This is the claim report's point in observational form: the graph is a reading
   whose parts can be named, not the whole of what moves a judge.
4. **The interventional study (section 4) should be run, with its expectation set by section 2.** The observational
   effects are of the size the design can detect (carriage swaps 17 to 21 points), and the type contrast is weak
   (0.31) but present, so the panel is worth its cost only if the question is whether the carriage effects are
   causal. The per-rater-pair question should not be put to a panel at MHS's depth; Wikipedia Talk's is where it
   could be.

## 4. The interventional design (c), scoped and costed

Not run. Designed so that it can be, if section 2 holds; priced so that the decision is a number.

**Stimuli.** 200 Measuring Hate Speech comments from the test comments with four or more raters, drawn to cover the
edge kinds where section 2's predicted effects are largest (a hostile edge at a protected group added or removed;
stated against highly deniable carriage; a supportive edge beside a hostile one). For each, Opus (the v8 drawer)
writes one edit under instructions to change exactly one named edge and leave every other edge, the dimensions and
the register as they are. Every edit is re-graphed by the same prompt, twice, and kept only if both re-graphs agree
with the original on every edge but the intended one and on the dimensions within the drawer's own repeat
disagreement (3.3 of 45 features, pilot-floor.md); the expected yield is about half, so 400 edits are drafted for
200 kept. No edited text is committed; edits live with the corpus under the data rules.

**Predictions, registered before any rating.** For each kept pair (original, edit) and each of three rater types
(the thresholds' tertiles of the training raters: strict, middle, ready) the model's predicted change in the yes
share, with its bootstrap interval from section 1, and the per-edge term it attributes the change to. A text-only
model's predicted change is registered beside it, so the test discriminates the graph's account from the text's.

**Panel.** Raters recruited on Prolific with a screener of 20 MHS comments whose ratings place them in a tertile
(section 1 of judge-inference.md: a dozen ratings identify a type at 0.90 agreement). 60 raters, 20 per type, each
rating 40 items (originals and edits never shown to the same rater, a week apart if they are), so each item has 6
ratings per type and each pair's per-type change rests on 12 ratings. MHS's own instrument (the ten items of the
survey) is used so the model's cutpoints apply.

**Scoring.** Per type, the correlation and calibration of predicted against observed changes over the 200 pairs,
with the text-only model as the reference; and, since an edit is an intervention on one edge, whether the observed
change by type matches the per-edge term by type (the readiest raters are predicted to move most on deniable edges,
the strictest least). The design is powered for a correlation of 0.3 at 200 pairs (95% interval half-width about
0.13); below that the per-edge terms do not predict interventions and the explanation fails.

**Cost.** 60 raters x 40 items x about 90 seconds at Prolific's recommended rate: about 60 hours of rater time,
roughly USD 900 including the platform fee and the screener; Opus edits and re-graphs on the subscription lane,
about USD 40 notional. Two weeks end to end.

## What is open

- The same intervals and pair test on Wikipedia Talk once its sample is graphed and fitted: at 150 ratings per
  core worker the per-rater-pair explanation has the data it lacks here.
- A posterior over the edge weights proper (the sampler extended to the global parameters) in place of the
  bootstrap, for a model fitted to convergence rather than stopped early.
- The interventional design of section 4, if the carriage effects are the question.
