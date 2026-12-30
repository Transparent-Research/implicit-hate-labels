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

Pairs found by matching edge keys (inventory node, carriage, valence, target type) over each seed's held-out
comments, at most 30 pairs per bucket of equal remaining edges: 28,380 pairs over five seeds, 10,682 swaps (same
nodes, one edge's carriage or valence differs) and 17,698 additions (one comment has one edge more). Every comment
has three or more raters; the observed difference in yes share between the two comments has sd 0.41. Four fitted
models predict each pair's difference from the raters who actually rated each comment: the one-axis edge model
(rater_scalar+comment), the same without edges (the 16 dimensions), text alone (the frozen embedding through the
rater model, nothing of the graph; 0.374 nats per vote on its own), and edges with the text residual
(rater_scalar+text+comment, 0.358). For the edge model the predicted difference is further split into the
**edge effect**, the change in its prediction when the differing edge is replaced by the other comment's version (or
removed), and the **rest** (the dimensions, the other edges, the raters).

Correlation of predicted with observed differences over pairs. Intervals are a bootstrap over comments, not pairs
(a comment reused across pairs and seeds is resampled once and each pair weighted by its two comments'
multiplicities); they are about 0.03 wide on a correlation:

| Pairs | n | Edge model | No edges | Text alone | Edges + text | Edges + text minus text alone [95%] | Edge effect alone | Rest alone |
|---|---|---|---|---|---|---|---|---|
| All | 28,380 | 0.572 | 0.449 | 0.641 | **0.682** | +0.042 [+0.028, +0.056] | 0.332 | 0.521 |
| Swaps | 10,682 | 0.594 | 0.487 | 0.671 | 0.710 | +0.039 [+0.018, +0.058] | 0.396 | 0.535 |
| Additions | 17,698 | 0.553 | 0.417 | 0.619 | 0.661 | +0.042 [+0.024, +0.059] | 0.277 | 0.508 |
| Hostile edge added | 12,186 | 0.541 | 0.400 | 0.601 | | | 0.248 | 0.496 |
| Supportive edge added | 3,780 | 0.507 | 0.370 | 0.637 | | | 0.146 | 0.486 |

Calibration: the slope of observed on predicted is 0.98 for the edge model and 0.98 for edges + text (1 is exact);
regressing the observed difference on the edge effect and the rest together gives 0.93 [0.83, 1.04] on the edge
effect and 1.00 on the rest. In fifths of the edge effect, observed differences run -0.12, -0.06, -0.02, +0.05,
+0.24 against edge effects of -0.08, -0.02, 0.00, +0.04, +0.19; the edge model over-predicts the top fifth
(+0.26) and text alone under-predicts it (+0.17), edges + text lands on it (+0.24).

Swaps by what changed (observed and predicted mean differences, the edge effect's share):

| One edge changes from | to | n | Observed | Predicted (edge model) | Edge effect |
|---|---|---|---|---|---|
| stated hostile | plausibly deniable hostile | 1,133 | -0.056 | -0.057 | -0.029 |
| plausibly deniable hostile | stated hostile | 1,012 | +0.113 | +0.078 | +0.043 |
| plausibly deniable hostile | highly deniable hostile | 186 | -0.071 | -0.072 | -0.026 |
| highly deniable hostile | plausibly deniable hostile | 216 | +0.086 | +0.081 | +0.031 |
| stated hostile | stated supportive | 1,032 | -0.247 | -0.208 | -0.049 |
| stated supportive | stated hostile | 880 | +0.156 | +0.193 | +0.107 |
| stated hostile | stated neutral | 1,085 | -0.206 | -0.175 | -0.005 |
| stated neutral | stated hostile | 911 | +0.118 | +0.153 | +0.012 |

The carriage swaps, the ones the deniability ordering predicts, come out at the predicted size: one step of
deniability on one edge moves the yes share by 6 to 11 points, observed and predicted alike. The valence swaps are
predicted too, but the model attributes them to the rest, not to the edge: a comment whose one hostile edge is
neutral in the paired comment also differs in its dimensions (empathy stance, harm pathway), and the edge term
itself carries 0.005 of a 0.18 difference. The graph's description of a valence change is spread over the
dimensions; the edge term holds the carriage.

**Per rater type.** Raters in tertiles of the fitted threshold (strict, middle, ready). Within a type, predicted
against observed differences correlate 0.45 to 0.47 (14,977 to 16,129 pairs with that type's raters on both
comments). The contrast between types, the ready raters' observed difference minus the strict raters' on the same
pair against the model's prediction of that contrast, correlates 0.21 [0.14, 0.27] over 7,298 pairs: the model
predicts not only how a pair of comments differs but, weakly, how the difference differs between kinds of judge.

## 3. Reading

1. **Between two comments the explanation holds; between two raters it does not.** The model's attribution of a
   vote-share difference to the one differing edge is calibrated (0.93 of the observed effect, interval [0.83,
   1.04]), the carriage swaps move the raters by the predicted amount, and the edges add to the best text
   side in predicting pair differences (0.641 to 0.682). But between two raters of one comment, the per-edge
   contribution survives its interval in one pair in eight, and the edges carry a median 3.5% of the gap. On MHS
   the graph explains what the pool reads in a text; it does not explain, edge by edge, what one judge weighs
   differently from another, because at a dozen ratings per judge that difference is a threshold.
2. **The structure is a finding and the single weight is an estimate.** Deniability's ordering of the weights
   holds in all 20 refits and the valence means have tight intervals; a single edge's weight has an interval as
   wide as itself. Any per-edge claim should be read at the level of carriage, valence and node class, not of
   the one edge, until the data per edge grows.
3. **Text alone predicts pair differences better than the graph alone**, as it predicts votes better (0.374 against
   0.390). The graph's advantage is additive and specific: carriage, which the edges hold and the text residual
   under-predicts at the extremes. This is the claim report's point in observational form: the graph is a reading
   whose parts can be named, not the whole of what moves a judge.
4. **The interventional study (section 4) should be run, with its expectation set by section 2.** The observational
   effects are of the size the design can detect (carriage swaps 6 to 11 points), and the type contrast is weak
   (0.21) but present, so the panel is worth its cost only if the question is whether the carriage effects are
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
