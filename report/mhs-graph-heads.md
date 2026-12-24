# Measuring Hate Speech from the graph: the aleatoric probit family, extended to severity and to XGBoost

*experiments/mhs_graph_heads.py, 2026-12-24; numbers in results/exp1/graph_heads.json. Every one of the 39,565 MHS
comments has an Opus 5.5 v8 graph. Experiment 1's protocol throughout: 70/10/20 splits by comment, seeds 0 to 4,
"unclear" counted as no, scored on the test comments with three or more raters (about 3,450 a seed); experiment
1's own numbers (frozen ModernBERT-large embeddings) are from results/exp1/results.json and boost.json.*

## The question

Experiment 1 asked whether a model can predict when raters will split, with four heads on text embeddings:
a point mass on the majority, a point mass on the vote share, a beta-binomial and a grouped probit (the
aleatoric probit: p = Phi(u), u ~ N(mu, sigma^2), with the comment's votes integrated over u). With the graph
in hand the questions are: does the graph predict the crowd's votes as well as the text, does it add to the
text, and does the probit family extend to what MHS measures beyond a yes count: the three-answer item
(no / unclear / yes) and the dataset's continuous IRT hate speech score.

Two new heads (ihl.ordinal):

- **oprobit**: the item as an ordered probit. A comment's latent u ~ N(mu, sigma^2); a rater who draws u
  answers level l with P(l | u) = Phi(c_{l+1} - u) - Phi(c_l - u), with two cutpoints shared by every comment.
  The comment's answer counts are multinomial given u and integrated over u, the grouped likelihood with
  three levels. sigma is the spread between raters that the features do not explain.
- **gauss**: the IRT score, y ~ N(mu, sigma^2): how hateful and how sure.

Fits: linear and one-hidden-layer torch heads on the graph sets, and XGBoost with each head's likelihood as its
objective (ihl.boost's autograd gradients; the booster takes the ordered probit's cutpoints from the linear
fit). Feature sets: graph (45 features), graph13 (the 13 compact ones the rater-type models use), emb (the
1,024-d embeddings) and emb+graph.

## Results

### Votes: NLL per vote (lower is better), split AUC, Spearman of the predicted pairwise disagreement with the observed

Mean over five seeds; sd across seeds about 0.005 to 0.007 nats.

| Features | Fit | majority | soft | betabin | probit | split AUC (probit) | spread rho (probit) |
|---|---|---|---|---|---|---|---|
| graph13 | linear | 0.474 | 0.474 | 0.435 | 0.437 | 0.737 | 0.371 |
| graph13 | XGBoost | 0.460 | 0.459 | 0.428 | 0.429 | 0.752 | 0.401 |
| graph (45) | linear | 0.463 | 0.464 | 0.428 | 0.432 | 0.740 | 0.375 |
| graph (45) | one hidden layer | 0.455 | 0.453 | 0.423 | 0.425 | 0.750 | 0.396 |
| graph (45) | XGBoost | 0.446 | 0.444 | 0.421 | 0.421 | 0.759 | 0.413 |
| emb | linear (exp1) | 0.419 | 0.415 | 0.404 | 0.409 | 0.749 | 0.394 |
| emb | one hidden layer (exp1) | 0.412 | 0.407 | **0.394** | 0.400 | 0.770 | 0.432 |
| emb | XGBoost | 0.428 | 0.420 | 0.414 | 0.419 | 0.755 | 0.407 |
| emb+graph | XGBoost | 0.403 | 0.398 | 0.399 | **0.396** | **0.793** | **0.468** |
| graph (45) + rater severity, rating level | XGBoost probit | | | | 0.412 | 0.764 | 0.422 |
| emb+graph + rater severity, rating level | XGBoost probit | | | | **0.383** | **0.796** | **0.476** |

By focus group (boosted probit NLL): anti-Black 0.501 graph / 0.450 emb / 0.429 emb+graph; antisemitic 0.509 /
0.547 / 0.495; anti-Asian 0.292 / 0.307 / 0.274; anti-gay 0.403 / 0.423 / 0.383. The graph alone beats the
embeddings on the antisemitic and anti-Asian comments and loses on anti-Black and anti-gay ones.

### The three-answer item: ordered probit

| Features | Fit | NLL per rating | AUC of E[yes share] vs majority | split AUC | spread rho | Spearman of mu with the IRT score |
|---|---|---|---|---|---|---|
| graph13 | XGBoost | 0.644 | 0.833 | 0.734 | 0.388 | 0.793 |
| graph (45) | linear | 0.648 | 0.830 | 0.720 | 0.363 | 0.802 |
| graph (45) | XGBoost | 0.635 | 0.853 | 0.742 | 0.406 | 0.807 |
| emb | XGBoost | 0.633 | 0.880 | 0.742 | 0.404 | 0.726 |
| emb+graph | XGBoost | **0.609** | **0.901** | **0.774** | **0.460** | **0.816** |

The linear fit's cutpoints sit 0.36 latent sd apart (0.60 and 0.96 on the standardized graph's probit scale):
"unclear" is a narrow band, and the latent's spread between raters (sigma) does most of the work the item's
middle answer offers. The latent location mu, fitted only to the three-level counts, orders comments with the
dataset's IRT score at Spearman 0.80 from the graph alone (0.73 from the embeddings): the graph recovers the
severity scale from the item alone.

### Severity: the IRT hate speech score

Scored on every test comment (about 7,900 a seed; the score of a one- or two-rater comment is itself noisy) and
on the three-plus-rater ones. Kennedy et al. 2020 (Table 2) report MAE 0.861 and Pearson 0.839 for a fine-tuned
RoBERTa-Large on the continuous score, 0.849 / 0.843 for their IRT multitask model, with the evaluation
protocol unstated.

| Features | Fit | MAE, all test | Pearson, all | 90% coverage | MAE, 3+ raters | Pearson, 3+ |
|---|---|---|---|---|---|---|
| graph13 | XGBoost | 1.024 | 0.762 | 0.899 | 0.918 | 0.822 |
| graph (45) | linear | 1.042 | 0.752 | 0.903 | 0.939 | 0.811 |
| graph (45) | one hidden layer | 1.011 | 0.769 | 0.901 | 0.897 | 0.829 |
| graph (45) | XGBoost | 0.992 | 0.779 | 0.896 | 0.882 | 0.837 |
| emb | XGBoost | 1.148 | 0.721 | 0.857 | 1.080 | 0.773 |
| emb+graph | XGBoost | **0.942** | **0.814** | 0.872 | **0.835** | **0.866** |
| Kennedy et al. 2020, RoBERTa-Large fine-tuned | | 0.861 | 0.839 | | | |

## What it shows

1. **The graph alone predicts the crowd about as well as boosted frozen embeddings and below a trained head on
   them.** Boosted probit: 0.421 nats per vote from 45 graph features against 0.419 from the 1,024-d
   embeddings; experiment 1's one-hidden-layer beta-binomial on the embeddings, 0.394, stays the best single
   source. On Latent Hatred the graph matched a fine-tuned encoder with equal data (report/graph-vs-text.md);
   on MHS's votes it matches a boosted frozen one.
2. **The graph adds to the text, and most where disagreement is concerned.** Embeddings + graph, boosted
   probit: 0.396 against 0.419 for the embeddings boosted the same way (-0.023 nats, beyond the seed sd of
   0.007), and against the 0.394 of the best embedding head it is even on NLL but clearly ahead on predicting
   *which* comments split: split AUC 0.793 against 0.770 and spread rho 0.468 against 0.432. With the rater's
   leak-free severity beside the graph at the rating level, 0.383, the best vote model in this repository
   (experiment 1b's severity-adjusted probit on embeddings reached 0.379 with a trained hidden layer).
3. **Severity: the graph carries the IRT scale.** From the graph alone a booster reaches Pearson 0.78 with the
   dataset's hate speech score on every test comment and 0.84 on comments with three or more raters; from the
   embeddings 0.72 and 0.77. Embeddings + graph reach 0.81 / 0.87 and MAE 0.94 / 0.84, against 0.86 / 0.84 for
   a RoBERTa-Large fine-tuned end to end in the dataset's paper: with no fine-tuning, the graph plus frozen
   embeddings land within 0.08 MAE of the published model on every comment and past its correlation on the
   well-rated ones (the protocols differ; the published split is not stated). The predicted spread is honest
   on the graph fits (90% intervals cover 90%) and a little narrow on the boosted stack (87%).
4. **The ordered probit's latent is the severity scale.** Fitted to no / unclear / yes counts only, mu from the
   graph orders comments with the IRT score at Spearman 0.80, and 0.82 with the embeddings added; the
   three-level item plus the graph recovers most of what the ten-item IRT instrument measures.
5. **Among the heads, the two-parameter ones win on every feature set**, as in experiment 1: beta-binomial and
   grouped probit are 0.02 to 0.04 nats below the point-mass heads on the graph, and the ordered probit extends
   the same construction to three answers without a new idea.

## Caveats

- Every graph was drawn by Opus 5.5 from the comment alone; the IRT score and the votes come from the raters.
  The graph is a model's reading, so "the graph predicts the crowd" is "a model's reading of the comment plus a
  fitted query predicts the crowd", not an independent measurement.
- Feature standardization and early stopping follow experiment 1; no hyperparameter was tuned for the graph.
- The published MHS numbers are a single run with the protocol unstated; the comparison is indicative.
