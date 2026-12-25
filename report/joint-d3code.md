# The joint rater-edge model on a second corpus: D3CODE

*experiments/d3code_graph.py, joint_d3code.py, src/ihl/d3code.py; numbers in results/exp5/joint_d3code.json. Written
2026-12-25.*

## The question

[joint-rater-edges.md](joint-rater-edges.md) fitted every Measuring Hate Speech (MHS) rating as an ordered-probit
read of the comment's edges, each with a weight learned from the ratings and scaled by the rater's position on a
learned axis. Five things there may be particular to MHS: the joint model beating the boosted probit with rater
severity; the per-edge weight being worth more than the edge type; one rater dimension being enough at seventeen
ratings per rater; demographics placing no new rater; and the population of raters reweighted by group barely
moving a verdict. D3CODE tests each on another corpus, another question and another population of judges.

## The corpus

D3CODE (Davani, Diaz, Baker and Prabhakaran, FAccT 2024; CC BY 4.0) releases every rating with a rater id: 4,554
English comments from Jigsaw's public collections, each rated for offensiveness on 0-4 by a median of 24 raters,
4,309 raters with 35 ratings each, balanced over eight regions (21 countries), gender and age, with each rater's
self-reported socio-economic status and six moral-foundation scores (care, equality, proportionality, authority,
loyalty, purity). Comments were drawn in strata: about half mention a social group (Jewish, Christian, LGB,
transgender, Muslim), a tenth carry moral language for one foundation, the rest are random. Of the public corpora
with per-rater labels (per-rater-datasets.md) it has the richest rater descriptors outside MHS and was the cheapest
to graph; Social Bias Frames is closer to Latent Hatred's domain but has ten times the posts.

Every comment was graphed with the v8 prompt in its MHS variant (d3code_graph.py; only the sentence naming the
comments' source changes), by Opus 5.5 on the subscription lane. Edge targets are placed in the node inventory
built for MHS and Latent Hatred, with an Opus pass assigning the target strings that inventory had not seen
(node_inventory.py's map prompt); relation phrases go through the MHS relation encoder and PCA. A model fitted on
either corpus therefore reads the other's graphs.

## Protocol

As MHS: 70/10/20 splits by comment (ihl.mhs.split), seeds 0-4. A rating of -1 ("did not understand") is dropped
(5,972 of 150,702). The vote is offensive, a rating of 2 to 4 (the release's own binary), and the five-level rating
is the model's one ordinal item. The headline is the vote NLL per rating averaged per comment over the test
comments, as in every MHS experiment. Priors were chosen on seed-0 validation.

The model is the one of joint-rater-edges.md, including its comment effect (a shared draw per comment,
integrated over the comment's ratings together), with the rater columns of D3CODE in place of MHS's: age band,
gender, region, country, socio-economic status and the six moral-foundation scores (42 columns). D3CODE's raters
differ far more than MHS's (a tenth of them never call a comment offensive), and validation chose a weaker prior
on the rater threshold than MHS (precision 1 against 10; 0.3 and 1 were equal); the embedding prior stays at 300.
The baseline is the same rating-level boosted probit with the rater's leak-free severity, on the 45 graph
features, on those plus the 42 rater columns, and on embeddings plus graph. 115 fits of the joint model and 15 of
the booster, five seeds each.

## Results

### 1. Votes on held-out comments

Offensive-vote NLL per rating, averaged per comment, 911 test comments per seed (all have three or more raters),
mean (sd) over five seeds; votes scored together and each vote alone, as in joint-rater-edges.md section 1.

| Model | Votes together | Each vote alone | Rating AUC |
|---|---|---|---|
| Booster + severity, 45 graph features | 0.506 (0.010) | 0.539 | |
| Booster + severity, graph + the 42 rater columns | 0.501 (0.010) | 0.531 | |
| Booster + severity, embeddings + graph | 0.536 (0.015) | 0.579 | |
| Joint model, graph only, one rater dimension | 0.527 (0.011) | 0.527 | 0.781 |
| **Joint model, graph only, with the comment effect** | **0.492 (0.009)** | **0.518** | 0.789 |
| Joint model + text residual | 0.510 (0.010) | 0.510 | 0.798 |
| **Joint model + text residual, with the comment effect** | **0.487 (0.010)** | **0.504** | 0.802 |

Paired over test comments, pooled over seeds, 95% intervals (each row's interval is below zero on every seed unless
noted):

| Difference | Pooled |
|---|---|
| Joint with the comment effect against the graph booster, votes together | -0.014 [-0.016, -0.012] |
| the same against the booster with the rater columns | -0.009 [-0.011, -0.008] |
| Joint + text with the comment effect against the graph booster | -0.019 [-0.021, -0.017] |
| Joint with the comment effect against the graph booster, each vote alone | -0.021 [-0.024, -0.019] |
| Joint without the effect against the graph booster, each vote alone | -0.012 [-0.016, -0.009] (three seeds of five) |
| the same against the booster with the rater columns | -0.004 [-0.007, -0.001] (one seed of five) |
| The comment effect (with against without) | -0.035 [-0.038, -0.033] |

The joint model with the comment effect is again the best vote model, and the effect matters twice as much as on
MHS (0.035 nats against 0.018): D3CODE's comments are short news and discussion comments whose offensiveness the
graph describes less fully, and raters split more. Without the effect, the joint model loses to the booster when a
comment's votes are scored together and wins when each is scored alone. The booster on embeddings overfits
(3,200 training comments for 1,069 features; one seed's single-vote score is 0.70), so text enters best through
the joint model's small residual.

### 2. What carries the gain

Paired against the one-dimensional model with the comment effect (votes together):

| Change | Paired difference |
|---|---|
| Edge weight from carriage, valence and target type only | -0.001 [-0.002, -0.000] |
| No edges (the 16 non-edge features) | +0.000 [-0.001, +0.001] |
| Rater threshold only | +0.002 [+0.002, +0.003] |
| Four rater dimensions | +0.001 [+0.000, +0.002] |
| The draw's sd one constant | +0.001 [-0.000, +0.001] (ns) |
| Text residual added | -0.005 [-0.005, -0.004] |

Without the comment effect, against the one-dimensional model: no rater at all +0.098 [+0.095, +0.101] over a
threshold; demographics only, no per-rater offsets, +0.085; a threshold alone +0.000; sixteen dimensions +0.002;
coarse edges -0.011 [-0.014, -0.008] and no edges -0.0045 [-0.007, -0.002] (both better than the learned per-edge
weights).

1. **On D3CODE the edges carry nothing the graph's other features do not.** The non-edge features (harm pathway,
   empathy stance from compassionate to contemptuous, overtness, extremism, mobilization, form) carry the graph's
   whole share; learned per-edge weights do no better than one weight per edge type, and without the comment effect
   they overfit (3,200 training comments against MHS's 27,700). Offensiveness, as D3CODE asked it, is about tone
   more than about whom a comment is against.
2. **The raters are the largest part of the model.** Knowing the rater's threshold is worth 0.098 nats (MHS
   0.021); one axis of edge scaling adds 0.002, and more dimensions nothing, at 24 training ratings per rater (MHS
   12). The person side is again one threshold and a little more.
3. **Demographics place a new rater, a little** (section 4).

### 3. The learned weights (seed 0, without the comment effect)

Hostile edges weigh +0.06, supportive +0.05, neutral +0.09: counter-speech does not lower an offensiveness reading
as it lowers a hate reading on MHS (-0.18). There is no deniability ordering (stated +0.05, highly deniable
+0.10). The one strong signal is the target type: hostility at protected groups weighs +0.17, every other type
+0.04 or less. The highest-weight targets are Christians, gay people, gay men, religious people, Black people,
Barack Obama and Jewish people; the lowest are corporations, police, Muslim immigrants, conservatives and an
unnamed public figure. Across the 53 targets with fifteen or more hostile edges in both corpora, D3CODE's node
weights correlate 0.39 with MHS's.

The rater axis tracks moral foundations: its position correlates -0.44 with care and +0.44 with purity (|r| 0.22
or less for the other four). Thresholds differ by region, from the readiest to call a comment offensive (Arab
Culture, then Latin America, Sub-Saharan Africa and the Indian sphere) to the least (Oceania, then Sinosphere).

### 4. New raters, and the population of judges

A tenth of the raters held out of training, their test ratings predicted from their 42 rater columns:

| Rater columns | Point at the group's center | With the spread of individuals |
|---|---|---|
| All 42 | -0.003 | **-0.011** (every seed) |
| Age, gender, region, country, SES | -0.001 | -0.008 (every seed) |
| Moral foundations only | +0.012 | -0.001 (ns) |

(vote NLL against the population average; held-out raters score 0.62 against 0.53 for raters seen in training.)
The first column is the test joint-rater-edges.md used: a new rater placed at their group's center with no
individual offset, one overconfident rater, against an average over the population. Where raters differ as much
as on D3CODE that point estimate loses what demographics know; averaging the group's center over the spread of
individual offsets seen in training is the right comparison, and with it demographics recover 0.011 nats of the
0.09 that separates a new rater from a known one. Region and country carry most of it; moral foundations add a
little on top and nothing alone.

Integrating over the raters seen in training, the population reweighted to each region predicts how that region's
raters judge held-out comments: across the eight regions the predicted and observed offensive shares correlate
0.99 (spread sd 0.044 predicted, 0.052 observed); across region x comment stratum (64 cells) 0.89. The misses are
specific: Arab Culture and Indian-sphere raters call comments about Muslims offensive about eleven points more
often than predicted (0.63 against 0.51, 0.56 against 0.45), a sensitivity to one group the single rater axis does not
carry. Raters high on care call 37% of comments offensive and those low on care 28% (predicted 38% and 29%). Integrating
over the Metropolis-within-Gibbs posterior on the rater offsets (200 samples, acceptance 0.30, about a minute,
under the fitted priors) helps a little, as on MHS: 0.535 against 0.537 at the MAP.

### 5. Across corpora, with no label of the target corpus

AUC of each population's expected vote against the other corpus's label (five seeds):

| Model | MHS raters on D3CODE | D3CODE raters on MHS | D3CODE raters on Latent Hatred |
|---|---|---|---|
| Joint, one rater dimension | 0.691 | 0.769 | 0.736 |
| with the comment effect | 0.692 | 0.779 | 0.748 |
| Coarse edges (carriage, valence, type) | 0.708 | 0.746 | **0.805** |
| No edges | 0.713 | 0.753 | 0.776 |
| Reference: the corpus's own population | 0.75 (D3CODE) | 0.875 (MHS) | 0.836 (LH crowd query); Opus asked for the crowd's verdict 0.857 |

D3CODE's coarse model, whose one strong weight is hostility at protected groups, predicts Latent Hatred's crowd
better than any MHS model (0.775 at best) and close to Opus asked for its own verdict (0.810). The richer the
weights, the more they belong to the corpus's question, as on MHS: learned weights transfer worse than coarse
ones to Latent Hatred from either corpus. Between MHS and D3CODE the pattern splits: D3CODE's learned weights read
MHS better than its coarse ones (0.77 against 0.75), MHS's learned weights read D3CODE worse (0.69 against 0.71).

The coarse D3CODE vote does not add to the Latent Hatred stack (joint_lh_stack.py on the 80/10/10 protocol, three
seeds, results/exp5/joint_lh_stack_d3code.json): fine-tune + graph 80.9 macro-F1 and 0.905 AUC, with the D3CODE
vote 81.1 and 0.905; the multi-task model + graph 81.9 with or without it. Alone it scores 0.796 AUC on that split.
Like the MHS vote, it is a reading the graph query already holds.

## Reading

1. **The joint model replicates as the best vote model**: with a shared draw per comment on both sides, it beats
   the booster by 0.014 nats on D3CODE and 0.022 on MHS, every seed. Its comment effect is what lets it beat the
   booster's shared draw; on a corpus of short comments and divided raters it is worth twice as much as on MHS.
2. **What the edges are worth depends on the question.** For hate speech (MHS) the learned per-edge weight is the
   largest effect in the model; for offensiveness (D3CODE) the edges add nothing to the graph's tone and harm
   dimensions. The graph's description is the same; the judges weigh different parts of it.
3. **The person side is one threshold and a little more**, on both corpora, at 12 and 24 training ratings per
   rater. Demographics do place a new rater once the spread of individuals is kept (0.011 nats on D3CODE), and a
   population reweighted by region reproduces regional verdicts on new comments almost exactly; what it misses is
   group-specific sensitivity, a second kind of rater difference that one axis cannot hold.

## What is open

- A rater embedding per target group (sensitivity to comments about Muslims, Jews, LGBTQ people separately), the
  difference section 4 shows the one-dimensional axis missing.
- Social Bias Frames and CREHate as further hosts; Wikipedia Talk for many ratings per rater.
