# Reading a judge from their ratings: how many graphed comments identify a rater's type

*experiments/judge_inference.py, 2026-12-24; numbers in results/exp3/judge_inference.json. Types: K=3 edge-weight
probit queries over the 13 compact graph features (ihl.judge_mixture, L2 100), fitted on the ratings of 80% of
MHS's 7,912 raters; the other 20% (about 1,600 raters, 6 to 26 ratings each) are the judges to be read. Three
seeds; every MHS comment has an Opus 5.5 v8 graph.*

## The question

Jesse's idea (2026-12-24): take the graph and an anonymous judge's ratings and run the type model backwards, to
the judge's likely edge weights and so their character. Measuring Hate Speech is where that can be trained and
tested, because its raters are linked across comments: fit the types on some raters, then reveal a held-out
rater's ratings one at a time and watch the posterior over types sharpen and their remaining ratings become
more predictable. Two companion questions: how much of a rating's uncertainty the rater's type explains against
the comment's shared latent (report/lh-type-pool.md found two raters of one comment correlating 0.6 on the probit
scale beyond the graph), and how many identifiable raters a pool survey needs to pin the pool's type shares,
which report/lh-type-pool.md found unidentifiable from majority labels without rater identities.

## Setup

For each held-out rater, five of their ratings (a random order's last five) are the evaluation set and the rest
are revealed one at a time. After n reveals the posterior over types is the pool prior pi times the likelihood
of the n ratings under each type's query, and the evaluation ratings are scored by the posterior-weighted mixture
(NLL per rating, lower is better). Two likelihoods:

- **independent**: each rating is Bernoulli(Phi(w_t . x + b_t)), the types as fitted.
- **comment term**: each comment has a shared latent u ~ N(0, 1.26^2) on the probit scale (the type-recovery
  estimate), whose posterior comes from the comment's *other* ratings under the pool mixture; a rater's vote
  is then read against what the comment's other raters already explain.

Baselines on the same evaluation ratings: one shared query (K=1, no rater information), and the type mixture
with no ratings revealed (the pool prior). The fitted pool: shares 0.21 / 0.59 / 0.20 for the least ready, the
mainstream and the readiest type (thresholds -2.08, -1.92, -1.31), the same three types as report/rater-types.md.

## Results

NLL per rating on the evaluation ratings, mean over three seeds (sd across seeds about 0.006):

| Ratings revealed | Independent | With the comment term | Max posterior | Type agrees with final |
|---|---|---|---|---|
| one shared query | 0.4596 | 0.3979 | | |
| 0 (pool prior) | 0.4589 | 0.3932 | 0.59 | 0.71 / 0.67 |
| 1 | 0.4564 | 0.3892 | 0.59 | 0.72 / 0.68 |
| 3 | 0.4521 | 0.3827 | 0.61 | 0.74 / 0.72 |
| 5 | 0.4495 | 0.3783 | 0.63 | 0.78 / 0.76 |
| 8 | 0.4450 | 0.3735 | 0.67 | 0.83 / 0.83 |
| 12 | 0.4436 | 0.3722 | 0.71 | 0.90 / 0.90 |
| all (6 to 21) | 0.4421 | 0.3689 | | |

Pool shares from identifiable raters: the posterior over pi from n sampled held-out raters, prior
Dirichlet(1, 1, 1), each rater's type left latent and integrated out by Gibbs sampling (a rater whose ratings
do not tell the types apart widens the posterior instead of counting as an observed type). The held-out raters'
soft shares are 0.21 / 0.58 / 0.20, matching the training pool.

| Raters sampled | sd of each share (least ready / mainstream / readiest) |
|---|---|
| 10 | 0.15 / 0.19 / 0.15 |
| 30 | 0.10 / 0.14 / 0.10 |
| 100 | 0.065 / 0.088 / 0.057 |
| 300 | 0.038 / 0.051 / 0.034 |
| 1,000 | 0.021 / 0.029 / 0.019 |

## What it shows

- **A judge can be read, slowly.** Each revealed rating lowers the NLL of the rest; after their 6 to 21 other
  ratings a rater's type posterior is worth 0.017 nats per rating over the pool prior (0.459 to 0.442), and
  0.024 with the comment term (0.393 to 0.369). The posterior's largest probability goes from 0.59 (the prior's
  mainstream share) to 0.71 after 12 ratings, and the type it will end at is already the most likely one for
  90% of raters by then. Three ratings move it little (0.61, 74%); eight is where the reading becomes
  reliable (0.67, 83%).
- **The comment is worth four times the judge.** Knowing what a comment's other raters said (through the
  shared latent) lowers the NLL by 0.062 nats (0.4596 to 0.3979 for one query); knowing the rater's type from
  all their ratings lowers it by 0.017 to 0.024. For predicting a vote, who else has rated the comment matters
  far more than who the rater is. That is the same ordering report/lh-type-pool.md found on Latent Hatred
  (type 8% of a vote's variance, the shared comment term 32%).
- **With rater identities the pool's shares come at a price; without them they are unavailable.** Because a
  rater's type stays uncertain after 6 to 26 ratings, a hundred linked raters pin each share only to about
  plus or minus 0.06 to 0.09 (one sd), three hundred to 0.035 to 0.05, a thousand to 0.02 to 0.03 (treating the
  soft type posteriors as observed counts would have claimed 0.04 at a hundred). report/lh-type-pool.md
  showed that no number of majority labels does it: the shares there came back 0.44 to 0.48 for a type whose
  true share is 0.20. A corpus that wants its pool read has to release rater ids (even anonymized), not just
  more labels.
- **Carried to Latent Hatred.** Its workers are anonymous and each post has one label, so none of this inference
  runs there. What carries is the pool reading already in report/lh-type-pool.md: each post's per-type P(yes)
  under MHS's shares and Latent Hatred's own threshold, labelled as a claim from MHS that Latent Hatred cannot
  score. The only multi-judge trace Latent Hatred releases is stage 2's second category label
  (extra_implicit_class) on 6,346 posts, a category disagreement rather than a hate vote.

## Caveats

- The types are fitted with ratings taken as independent; the comment-term reading reuses those queries with
  the latent added (ihl.pool_mixture's construction keeps each type's marginal P(yes) unchanged), and sigma is
  fixed at the type-recovery estimate rather than refitted with the held-out raters.
- Beyond 12 revealed ratings fewer than 950 raters remain per seed and the curve is noisy; the table stops there.
- The agreement column measures stability of the argmax, not correctness: the final type is the model's own
  reading, there is no ground truth for a rater's type.
