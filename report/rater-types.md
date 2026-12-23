# Rater types over the graph: do raters differ in which edges count?

*experiments/judge_clusters.py on every Measuring Hate Speech rating of a graphed comment. Two fits: 2026-12-21 on
the 300 drawn raters (5,069 ratings of 3,417 comments; results/exp3/judge_clusters_mhs_v8_raters_drawn_*.json) and
2026-12-22 on all 7,912 raters after the routed rounds (75,948 ratings of 10,417 comments;
results/exp3/judge_clusters_mhs_v8_all_all_*.json).*

## The question

Each rater is one of K latent types; a type answers "is this comment hate speech?" with a probit query over the
comment's graph features, P(yes) = Phi(w_k . x + b_k). Two mixtures: types that share w and differ only in
threshold b (strict and lenient raters), and types with their own w (raters who differ in which edges count). If
the second predicts held-out ratings better than the first, raters differ in kind, not only in degree. K is chosen
on validation; test negative log-likelihood per rating is the score. Held-out comments (every rating of a fifth of
the comments) test whether the types carry to posts they were not fitted on; held-out ratings (one per rater) test
them on seen comments.

## Results

Test negative log-likelihood per rating, lower is better.

| Fit | Holdout | One query | Threshold types | Edge-weight types |
|---|---|---|---|---|
| 300 raters, 3,417 comments | comment | 0.5147 | **0.5012** (K=2) | 0.5069 (K=2); worse for K >= 3 |
| 300 raters, 3,417 comments | rating | 0.4657 | 0.4459 (K=2) | 0.4414 (K=3) |
| 7,912 raters, 10,417 comments | comment | 0.5287 | 0.5180 (K=4) | **0.5170** (K=3) |
| 7,912 raters, 10,417 comments | rating | 0.4485 | 0.4378 (K=5) | **0.4351** (K=4) |

With 300 raters, edge-weight types overfitted past K=2 and the threshold mixture was the safer model: the
2026-12-21 reading was "strictness carries over to new comments, edge weights do not yet". With 7,912 raters and
three times the comments, edge-weight types are chosen on validation for both holdouts and beat threshold types
on test, on new comments as well as seen ones. The margin is small (0.001 to 0.003 nats per rating against the
threshold mixture, 0.012 to 0.013 against one query), and on seen comments the comment's own yes rate from other
raters (0.3734) still beats every graph model, as it should with hundreds of ratings per linking comment.

The three edge-weight types on held-out comments (assignment sharpness 0.76):

| Type | Share | Threshold b | What counts most | Ideology share (extremely conservative / extremely liberal) |
|---|---|---|---|---|
| 0, the mainstream query | 72% | -2.20 | empathy stance +1.72, harm pathway +0.86, criminal category -0.69, mobilization +0.51 | 0.71 / 0.72 |
| 1 | 13% | -1.91 | empathy stance +0.63, mobilization +0.47, political extremism +0.46, individual +0.43 | 0.12 / 0.13 |
| 2, the readiest to say hate | 15% | -1.17 | empathy stance +1.16, harm pathway +0.66, individual +0.45, mildest harm +0.29 | 0.18 / 0.14 |

The types are nearly flat across ideology: the readiest-to-say-hate type is 18% of extremely conservative raters and
14% of extremely liberal ones, and the mainstream type is 71% of both. On held-out ratings, with four types, the
type that says hate most readily (29%, b -1.53) is 33% of extremely conservative and 26% of extremely liberal raters,
and the strictest (27%, b -3.83, empathy stance +3.19) is 25% of extremely conservative and 28% of extremely
liberal, and one type (21%) is defined by hostility toward institutions counting strongly against hate (-4.61).
So the types the mixture finds are real and carry to new comments, but they are mostly not ideological types;
the ideology gradients in report/rater-ideology.md are a shift within the mainstream query, not a separate type.

## What changed with the data, and what did not

The ratings on graphed comments went from 5,069 (300 raters) to 75,948 (every rater), and the comments from 3,417
to 10,417; the new comments are the routed rounds' comments with three or more raters, so the share of rows on
the 70 linking comments fell and every test score rose (the new comments are harder than the linking ones, which
have hundreds of ratings each). The L2 penalty chosen on validation moved from 0.01 to 100 for the comment holdout.
Gender adds nothing to the pooled query (results/exp3/judge_gender_mhs_v8_all_all_rating.json: the group x feature
block changes test likelihood by 0.0001 and every term is within a third of its standard error), as before.
