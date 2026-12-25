# Raters and edges modeled jointly: continuous edge weights, learned from the judges

*experiments/joint_rater_edges.py, src/ihl/joint.py, joint_baseline_percomment.py, joint_lh_stack.py; numbers in
results/exp5/joint_rater_edges.json and joint_lh_stack.json. Written 2026-12-25.*

## The question

Every model of the graph so far read an edge as present or absent with a type (28 indicators) and asked the judge
for one weight per type. The edge-weight experiments (edge-weights.md) asked the LLM for a strength and read one
from the text, and neither helped, because the weight that matters is the judge's, not the writer's. This models
it that way: each edge gets a continuous weight learned from 135,556 ratings, and each of the 7,912 Measuring
Hate Speech raters gets an embedding that masks or amplifies edges of their own kind. Two questions:

1. Does a model of rater x edge beat the best per-rating models (the boosted probit with the rater's leak-free
   severity: 0.412 nats per vote from the graph, 0.383 from embeddings + graph)?
2. Can the rater population be integrated out, so that one graph gives the expected verdict of a pool of judges,
   reweighted to any demographic mix, including on a corpus whose raters are unknown (Latent Hatred)?

## The model

One latent utility per rating,

    u_ij = sum_e w(h_e) exp(z_j . M h_e) + a . x_i + z_j . N x_i + b_0 + b_j,

read by each of the ten survey items (hate speech with three levels, nine five-level items on respect, insult,
humiliation, status, dehumanization, violence, genocide, attack or defend, sentiment) through an ordered probit
with its own slope and cutpoints; the hate item's slope is fixed at one, and the hate vote is its top level.

- h_e encodes an own edge of the comment's graph: the target's node in the 610-node inventory (node_inventory.py),
  the relation phrase (frozen ModernBERT-large, PCA to 128), carriage (stated; implied at deniability none,
  plausible, high), valence and target type, through one tanh layer to 32 dimensions. w(h_e) is a linear read of
  it: the edge's weight for the average rater, continuous, and the same function for every comment.
- z_j = A d_j + eps_j is rater j's 16-dimensional embedding: a linear map of their 52 demographic indicators
  (gender, transgender, education, income, ideology, race, religion, sexuality, age) plus their own offset under a
  Gaussian prior. exp(z_j . M h_e) multiplies the edge's weight: 1 for the average rater, above for a rater who
  counts that kind of edge more. z_j . N x_i does the same for the 16 non-edge features; b_j is the rater's
  threshold, also demographics plus an offset.
- MAP fit by Adam with early stopping on the validation hate-vote NLL; then Metropolis-within-Gibbs over every
  rater's offsets with the global parameters fixed, all raters in parallel on the GPU, for a posterior over each
  rater and for population averages that integrate over it. The identifiability of scale is fixed by the hate
  item's unit slope and the priors on the offsets.
- The comment effect (added after the first round of results, section 2b): each comment's utility carries a
  shared draw s_i e_i, e_i ~ N(0, 1), common to all its raters and items, with s_i a softplus of a linear read of
  the comment's non-edge features. It is what the graph does not explain about the comment, and it is integrated
  out by Gauss-Hermite over all the comment's ratings together, exactly as the booster's probit integrates its
  comment draw. The sampler is run on the model without it, whose raters are independent given the globals.

Protocol as mhs-graph-heads.md: 70/10/20 splits by comment, seeds 0-4, "unclear" counted as no, test comments
with three or more raters, hate-vote NLL per rating averaged per comment. Raters are seen in training through
their other ratings, as the severity baseline saw them. Held-out raters: a tenth of the raters' ratings never
enter training, and their ratings of test comments are scored from demographics alone, against no rater
information.

Ablations, each the full model minus one thing: no rater at all (one shared query); a rater threshold only; a
one-dimensional rater (severity-like); demographics only (no offsets); hard edges (the weight from carriage,
valence and type alone, no node or relation); no edges (the 16 non-edge features); the hate item only (no
auxiliary items); and the full model plus a text residual (the comment's frozen embedding through a small net),
the upper bound that shows the graph's share.

Priors and the auxiliary items' weight were chosen on seed-0 validation (36 fits): a weak prior on each rater's
threshold (precision 10), a strong one on their embedding offset (300), auxiliary items at half weight. Training
is non-monotone (good at epoch 1, worse while the rater offsets fit, better again from epoch 10 or so), so early
stopping waits at least 12 epochs; a first pass with a patience of four stopped some fits at epoch 1 and is not
reported. The booster baseline was rerun to keep its per-comment losses (joint_baseline_percomment.py), and
reproduces its recorded numbers on every seed, so every comparison below is paired over the same test comments.

## Results

### 1. Votes on held-out comments

Hate-vote NLL per rating, averaged per comment, test comments with three or more raters, mean (sd) over five
seeds, scored two ways. **Votes together** is the repository's metric since experiment 1: minus the log
probability the model gives the comment's observed votes jointly, per vote. The booster's probit gives a comment's
raters a shared draw and integrates it out, so raters who agree score better together than apart; the joint model
as first specified has no shared draw, and its votes-together score is the mean of its per-vote scores. **Each
vote alone** scores every vote by itself, the model's prediction for one rater (for the booster, its probit
averaged over the draw: Phi(mu / sqrt(1 + sigma^2))). The first results compared the joint model's score with the
booster's votes-together score; the table now gives both, and adds the joint model with the same shared draw.

| Model | Votes together | Each vote alone | Rating AUC |
|---|---|---|---|
| Booster + leak-free severity, 45 graph features (mhs-graph-heads.md) | 0.412 (0.006) | 0.440 (0.007) | |
| Joint model, graph only, one rater dimension | 0.408 (0.009) | 0.408 (0.009) | 0.898 |
| **Joint model, graph only, with the comment effect** | **0.390 (0.006)** | **0.402 (0.007)** | 0.895 |
| Booster + severity, embeddings + graph | 0.383 (0.007) | 0.396 (0.007) | |
| Joint model + text residual | 0.364 (0.006) | 0.364 (0.006) | 0.921 |
| **Joint model + text residual, with the comment effect** | **0.358 (0.007)** | **0.362 (0.007)** | 0.918 |

Paired over test comments, pooled over seeds (resampling within seed), 95% intervals; every row below is below
zero on all five seeds except the first:

| Difference in vote NLL | Votes together | Each vote alone |
|---|---|---|
| Joint (graph only) against the graph booster | -0.004 [-0.008, -0.000] | -0.032 [-0.036, -0.028] |
| Joint with the comment effect against the graph booster | -0.022 [-0.025, -0.019] | |
| Joint + text against the embeddings + graph booster | -0.019 [-0.023, -0.016] | -0.033 [-0.036, -0.029] |
| Joint + text with the comment effect against the embeddings + graph booster | -0.025 [-0.028, -0.022] | |
| The comment effect, graph only (with against without) | -0.018 [-0.020, -0.016] | -0.005 [-0.007, -0.003] |

The joint model is the best vote model in this repository under either scoring, with or without text, and it is
the more readable one: every number it uses is an edge weight, a rater position, a threshold or a comment's
unexplained spread. Scored one vote at a time its lead over the booster is 0.03 nats; scored the booster's way,
with the shared draw on both sides, 0.022 (graph) and 0.025 (with text). The comment effect helps even single
votes: without it, what the graph does not explain about a comment has to be absorbed by its edges. (The joint
text residual and the booster read the same cached ModernBERT-large embeddings, so the text comparisons are like
for like.)

### 2. What carries the gain: ablations, paired against the one-dimensional model

| Change | Vote NLL | Paired difference |
|---|---|---|
| Edge weight from carriage, valence and target type only (no node, no relation) | 0.457 | +0.048 [+0.045, +0.052] |
| No edges (the 16 non-edge features) | 0.474 | +0.066 [+0.062, +0.070] |
| Rater threshold only, no rater-specific edge factor | 0.415 | +0.006 [+0.004, +0.008] |
| No rater at all (one shared query) | 0.434 | threshold against none: -0.021 [-0.023, -0.019] |
| Demographics only, no per-rater offsets | 0.425 | |
| Two rater dimensions / four / sixteen | 0.410 / 0.408 / 0.409 | 2-d +0.003 [+0.001, +0.004]; 16-d +0.002 [-0.000, +0.003] |
| Hate item only, no auxiliary items | 0.413 | |
| Nonlinear read of the non-edge features | 0.411 | |

1. **The continuous edge weight is the largest effect in this study.** Replacing each edge's learned weight by a
   weight per (carriage, valence, target type), the 28-indicator view every earlier model used, costs 0.048 nats
   per vote, more than the raters do (0.026 from no rater to the one-dimensional model). Inside a target node the weight
   varies almost as much as between nodes (sd 0.16 against 0.19 on hostile edges): the relation and its
   carriage matter as much as whom it targets, so a hard threshold per edge type throws away half the signal.
2. **Raters differ in which edges count, along one axis.** A one-dimensional rater factor on the edges beats a
   threshold alone by 0.006 nats on every seed; a second dimension or more adds nothing at about twelve training
   ratings per rater, and the sixteen-dimensional embedding the design started from is no better than one.
3. **Demographics barely place a rater.** Per-rater offsets are worth 0.016 nats over demographics alone. On
   raters held out of training entirely (a tenth of them, scored only from demographics), the demographic
   embedding at the group's center with no individual offset equals the population average (-0.0007, seeds
   straddling zero). That point estimate is one overconfident rater; averaging the group's center over the spread
   of individual offsets seen in training (added 2026-12-25 with joint-d3code.md, where it matters more) gives
   -0.002 on every seed, for the one-dimensional model and the threshold alike: real, and small. Consistent with
   judge-inference.md: who a rater is shows in a dozen of their ratings far more than in their survey.

### 2b. With the comment effect

The ablations of section 2, refitted with the comment effect, paired against the one-dimensional model with it
(votes together, five seeds):

| Change | Votes together | Paired difference |
|---|---|---|
| One-dimensional model with the comment effect | 0.390 | |
| Edge weight from carriage, valence and target type only | 0.417 | +0.027 [+0.024, +0.029] |
| No edges | 0.425 | +0.035 [+0.033, +0.038] |
| Rater threshold only | 0.392 | +0.002 [+0.001, +0.003] |
| Four rater dimensions | 0.391 | +0.001 [-0.001, +0.002] |
| The draw's sd one constant, not read from the comment | 0.391 | +0.001 [-0.000, +0.003] |

The per-edge weight is still the largest effect, but worth 0.027 nats rather than 0.048: part of what the learned
weights carried without the effect was comment-level variation the graph does not describe. The rater axis
shrinks to 0.002 over a threshold, and more dimensions still add nothing. The weights keep their shape (seed 0):
stated hostile edges +0.14, implied with no deniability +0.17, plausibly deniable +0.07, highly deniable -0.06;
supportive edges -0.27; hostility at individuals +0.26, at protected groups +0.10, at institutions -0.07 and at
abstract ideas -0.07; liberal raters again sit apart from conservative ones on the rater axis.

### 3. The learned weights (seed 0, hostile own edges on training comments)

| Carriage | Edges | Mean weight |
|---|---|---|
| Stated | 41,281 | +0.111 |
| Implied, deniability none | 1,347 | +0.120 |
| Implied, plausibly deniable | 10,665 | +0.062 |
| Implied, highly deniable | 1,212 | -0.029 |

Deniability lowers an edge's weight monotonically, learned from the raters with no ordering imposed. Supportive
edges weigh -0.181 (counter-speech lowers the hate reading), hostile +0.098, neutral +0.095. By target type,
hostility at individuals weighs +0.195 and at protected groups +0.088, while hostility at institutions (-0.087)
and abstract ideas (-0.101) counts against hate. Highest-weight hostile nodes: gay men (+0.51), social justice
warriors, people with intellectual disabilities, brown people, gay people; lowest: feminism (-0.43), Kashmiri
Muslims, refugees, Christianity, corporations (low weights on protected targets come from edges where the
hostility is political rather than identity-based, which MHS raters do not call hate).

The rater axis (one dimension): a rater at one end amplifies hostile edges toward Indian people, gay men and gay
people, Black people and Native Americans; at the other, toward Israel, China, CNN, ICE, mainstream media,
anti-racists and feminism. Liberal raters sit toward the first end and conservatives toward the second (mean
position -0.57 for liberal raters against -0.45 for extremely conservative ones), which moves an edge's factor by
about ten percent between the ideology extremes. The direction matches rater-ideology.md; the size is small.

### 4. The posterior over raters, and the population of judges

Metropolis-within-Gibbs over all 7,912 raters' offsets at once (given the global parameters each rater's offsets
are conditionally independent, so a Gibbs sweep over raters runs in parallel): 3,000 steps, 1,000 burn-in, 200
samples, acceptance 0.30, 9 minutes on the GPU. Averaging the predictive over the posterior instead of using the
MAP offsets lowers seed 0's test vote NLL from 0.402 to 0.399.

Integrating over the population, one graph gives the expected verdict of a pool. The population average predicts
the majority of a test comment's own raters at AUC 0.875. Reweighted to an all-conservative or all-liberal pool of
MHS raters, the expected yes rate moves by under one point overall (0.222 against 0.218) and by group (anti-gay
0.340 against 0.345, antisemitic 0.263 against 0.256): on MHS, a pool's ideology barely changes its verdicts.

### 5. Carrying the MHS judges to Latent Hatred

With no Latent Hatred label, the MHS raters' expected vote on each Latent Hatred graph, MAP raters, five seeds:

| MHS model | AUC on Latent Hatred's crowd label |
|---|---|
| Joint, one rater dimension (posterior-averaged, seed 0) | 0.708 (0.727) |
| Joint, sixteen dimensions | 0.717 |
| No rater | 0.694 |
| Hard edges (carriage, valence, type) | 0.733 |
| No edges (16 non-edge features) | 0.775 |
| With the comment effect: joint / hard edges / no edges | 0.708 / 0.708 / 0.745 |

The ordering reverses. The weights that fit MHS raters best are the most specific to MHS's question ("is this
hate speech?", where hostility at an individual counts) and transfer worst to Latent Hatred's (implicit hate
against groups); the coarse dimensions transfer best. For comparison, the Latent Hatred crowd's own graph query
scores 0.836 and Opus asked for the crowd's verdict 0.857 (final-assessment.md). As everywhere in this repository,
the judge and the question have to be named: learned weights are a judge's weights.

In the Latent Hatred stack (80/10/10, three seeds; joint_lh_stack.py) the MHS vote adds nothing once the LLM's graph
is in (0.000 AUC, both text sources; the multi-task stack stays at 81.9 macro-F1) and adds 0.004 to 0.011 AUC to
text alone, less than the graph's 0.025: it is a weaker copy of what the graph already carries.

**Characterizing the Latent Hatred pool collectively** (no rater ids, so the fallback for such corpora: rater features,
characterized as a group). The crowd's majority label modeled as a mixture of the MHS ideology groups' expected
votes, with a calibration for the different question: every bootstrap resample puts all the weight on liberal
raters (MHS population: 54% liberal), but the gain over the MHS population's own mix is 0.002 nats and 0.002 AUC
on test, because the groups' per-post predictions correlate at 0.994 or more. The tilt is consistent and the
effect negligible; majority labels identify the pool's direction, not its size.

## Reading

1. **Learning the weights from the judges works where asking for them did not.** The edge-weight experiments asked
   the LLM for a strength and read one from the text, and neither helped. Learned from 135,556 ratings, a
   continuous weight per edge is worth 0.048 nats per vote over the edge type (0.027 once each comment has its own
   unexplained draw), and the joint model beats the repository's best vote models, graph-only and with text,
   whether each vote is scored alone or a comment's votes together.
2. **The person side is small and one-dimensional.** Thresholds carry most of what is known about a rater; one
   axis of edge amplification adds a little more; demographics place a new rater only slightly (0.002 nats). The design's sixteen-dimensional
   rater embedding and its demographic prior are not supported by twelve ratings per rater; a corpus with hundreds
   per rater (Wikipedia Talk, per-rater-datasets.md) is where more dimensions could show.
3. **Weights are a judge's, and do not travel.** The richer the learned weights, the better they fit MHS raters
   and the worse they predict another corpus's crowd. A joint model is fitted to a judge and a question.

## What is open

- A second host corpus: D3CODE is done (joint-d3code.md). Social Bias Frames and CREHate remain, each needing its
  posts graphed with the v8 prompt; and Wikipedia Talk (median 428 ratings per worker) to test whether more rater
  dimensions appear with more ratings per rater.
- A full posterior over the global parameters (edge weights included), not only the rater offsets, for
  intervals on each edge's weight.
