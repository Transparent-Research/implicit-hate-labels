# Latent Hatred through MHS rater types: can a majority label carry a pool of judges?

*experiments/type_recovery.py and experiments/lh_pool.py, 2026-12-23. Rater types: three edge-weight types
(ihl.judge_mixture, L2 100) on the 13 compact graph features, fitted on MHS ratings; the pool model is
ihl.pool_mixture. Results in results/exp3/type_recovery_k3.json and results/exp2/lh_pool.json; per-post readings
(ids and numbers, no text) in outputs/preds/lh_pool_seed*.npz.*

## The question

Latent Hatred releases one label per post, the majority of three anonymous workers, and no rater identities. The
plan in NEXT.md (2026-12-21) borrows the rater types fitted on MHS, where every rater is linked across comments,
and asks Latent Hatred only for its pool's type shares pi and a threshold shift delta (its question, "implicit
hate", is not MHS's "hate speech"). Learned on the train split, the pool would give each test post not only a
centroid, pbar = sum_t pi_t P_t(yes | graph), but a distribution: each type's P(yes) with its share.

Two things limit this before any data. A mixture of Bernoullis is a Bernoulli: if each worker is an independent
draw from the pool, the three votes on a post are independent Bernoulli(pbar), so how far the types part on a post
leaves no trace in its label (nor would it in the three votes, since no worker IDs link posts). The per-type
profile on Latent Hatred is therefore carried from MHS, never scored on Latent Hatred. And pi is identified only
through how pbar moves with the graph from post to post, which trades off against delta. The recovery test asks
whether that is enough, on MHS, where the answer is known.

## The model

Type t says yes to post i with probability Phi(eta_it + delta), eta_it = w_t . x_i + b_t from MHS. The label is the
majority of three workers, each of a type drawn from pi. Raters of one comment also share a comment term
u_i ~ N(0, sigma^2) on the probit scale: given u_i a type-t worker says yes with Phi((eta_it + delta) sqrt(1 +
sigma^2) + u_i), which over u is still Phi(eta_it + delta), so the types fitted with ratings taken as independent
stay as they are. sigma is fitted on MHS from the joint votes on each comment with each rater's type posterior
(pool_mixture.fit_sigma) and carried to Latent Hatred; pi and delta are fitted on the majority labels by Gauss-Hermite
quadrature over u.

## The types on all of MHS

On all 135,556 ratings of the 39,565 graphed comments (7,912 raters) the three types are 20% / 61% / 19%, with
thresholds -2.12, -1.91, -1.31; fitted on each half of the comments for the recovery test they are 21 / 59 / 20 and
21 / 59 / 19, with the same leading weights:

| Type | Share | b | What counts most |
|---|---|---|---|
| 0, least ready to say yes | 20% | -2.08 to -2.12 | empathy stance +0.87 to +0.89, political extremism +0.62 to +0.65, implied clear protected-group hostility +0.58 to +0.61, criminal category -0.56 to -0.61 |
| 1, the mainstream query | 59% | -1.91 to -1.95 | empathy stance +1.42 to +1.47, harm pathway +0.79 to +0.82, implied clear hostility +0.63, criminal category -0.49 to -0.55 |
| 2, readiest to say yes | 20% | -1.30 to -1.35 | empathy stance +1.25 to +1.30, harm pathway +0.84 to +0.87, mildest harm pathway +0.52 to +0.56, individual +0.40 to +0.43 |

These differ from the 2026-12-22 fit on 10,417 comments (72 / 13 / 15, report/rater-types.md): with all of MHS the
mainstream type gives up share to both sides. K = 3 and the penalty were kept from that fit, not chosen again.
The types' queries are close: across held-out comments their P(yes) correlate 0.87 to 0.96, and the variance
between types averages 0.013 against a single vote's Bernoulli variance of 0.15.

## Raters of one comment agree far beyond the graph

On the 8,641 held-out comments of each half (about 29,000 ratings), the comment term is large: sigma 1.24 and
1.28, a latent correlation between two raters of the same comment of 0.60 and 0.62 on the probit scale, improving
the joint likelihood of each comment's votes by 0.15 nats per comment (1.589 to 1.439; 1.571 to 1.417). Most of
what makes raters of a comment agree is not in the 13 graph features. Without the term the votes of three raters
look far more independent than they are:

| Yes votes of three (first half; the second agrees within 0.01) | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| Observed | 0.559 | 0.195 | 0.134 | 0.112 |
| Predicted, independent raters | 0.466 | 0.276 | 0.179 | 0.079 |
| Predicted, with the comment term | 0.547 | 0.178 | 0.134 | 0.142 |

## Recovery test: pi is identified in principle, not in practice

Each half's comments with three or more ratings are reduced to one majority-of-three label per comment, rater IDs
dropped, and pi and delta fitted with the types fitted on the other half. In the real arm the truth is the mean
type posterior of the raters drawn (20 draws of three raters per comment), and delta should come back near 0. In
the simulated arm the labels come from the model itself (30 repeats), on the half's comments and on Latent Hatred's
graphs resampled to its train split (12,235).

Real MHS majority labels (truth about 0.20 / 0.59 / 0.20; spread over draws 0.002 to 0.02):

| Fit | pi, first half | delta | pi, second half | delta |
|---|---|---|---|---|
| plain link, P(label) = pbar | 0.27 / 0.58 / 0.15 | -0.11 | 0.20 / 0.54 / 0.26 | -0.26 |
| majority of three | 0.64 / 0.00 / 0.36 | +0.14 | 0.61 / 0.00 / 0.40 | +0.08 |
| majority of three, delta fixed at 0 | 0.55 / 0.00 / 0.45 | 0 | 0.56 / 0.00 / 0.45 | 0 |
| majority + comment term | 0.48 / 0.22 / 0.30 | -0.01 | 0.44 / 0.19 / 0.38 | -0.12 |
| majority + comment term, delta fixed at 0 | 0.49 / 0.22 / 0.29 | 0 | 0.52 / 0.18 / 0.30 | 0 |

Simulated on Latent Hatred's graphs at its train size (first half's types; the second and the MHS graphs agree):

| Labels drawn from | Fitted without the comment term | Fitted with it |
|---|---|---|
| no comment term, pool 0.20 / 0.59 / 0.20, delta 0 | 0.21 / 0.59 / 0.20, delta +0.02 (rmse 0.03 to 0.05) | 0.00 / 1.00 / 0.00 |
| no comment term, even pool, delta +0.3 | 0.33 / 0.32 / 0.35, delta +0.28 | 0.00 / 0.81 / 0.19 |
| comment term, pool 0.20 / 0.59 / 0.20, delta 0 | 0.58 / 0.06 / 0.36, delta +0.18 | 0.18 / 0.62 / 0.20, delta -0.01 (rmse 0.04 to 0.07) |
| comment term, even pool, delta +0.3 | 0.57 / 0.00 / 0.43, delta +0.42 | 0.34 / 0.32 / 0.34, delta +0.30 (rmse 0.04 to 0.07) |

When the model is right, a Latent Hatred-sized set of majority labels recovers pi to about 0.05 per share and
delta to about 0.04, with or without the comment term, so the shares are identified in principle. The plain link
of the original plan collapses onto the mainstream type whenever the labels are majorities. Fitting without the
comment term labels drawn with it reproduces the real arm's failure closely (the mainstream type vanishes, delta
rises), which is how the term was found. With it, the real arm's delta and vote counts come right, but pi does
not: 0.44 to 0.48 for the least ready type against 0.20, and 0.19 to 0.22 for the mainstream against 0.59. The model
still misfits how P(yes) moves with the graph by about as much as the types differ from each other, and pi
absorbs it. The plain link's near-right pi on the real arm is two errors cancelling: it treats the label as one
vote, which the strongly correlated real votes nearly are, and it collapses on every simulated set.

## Latent Hatred

Fitted on train and validation (16,312 posts) of each of five seeds, scored on test (4,079), mean over seeds:

| Model | Free parameters | Test NLL | AUC | ECE |
|---|---|---|---|---|
| MHS types; pi and delta fitted; majority + comment term (the plan) | 3 | 0.530 | 0.783 | 0.026 |
| the same without the comment term | 3 | 0.536 | 0.783 | 0.045 |
| the same with the plain link | 3 | 0.531 | 0.782 | 0.030 |
| MHS types and MHS pool, delta fitted | 1 | 0.541 | 0.773 | 0.039 |
| Direct query: probit on the same 13 features | 14 | **0.480** | **0.828** | 0.021 |
| Direct query on all 45 graph features | 46 | 0.469 | 0.835 | 0.015 |

The pool loses to the direct query by 0.047 to 0.054 nats and 0.041 to 0.052 AUC on every seed (paired bootstrap
intervals all exclude 0), and holding the pool at MHS's shares costs another 0.011. The plan's test was "if the
mixture matches or beats the direct query with far fewer parameters, the MHS types transfer": they do not. Latent
Hatred's crowd counts the graph's edges in a way no mixture of the three MHS types reaches.

The fitted pool is 0.37 / 0.00 / 0.63 with delta +0.16, steady across seeds (sd 0.006) and bootstrap (sd 0.02),
and it is the same pattern that failed recovery on MHS, so it is not a reading of who Latent Hatred's workers were:
precise, and biased by an amount the recovery test puts at 0.2 to 0.4 per share. delta under MHS's own pool is +0.42 on
the probit scale (Latent Hatred's crowd says yes more readily to its question than MHS raters to theirs), but with
the query shapes differing it is a summary, not a clean threshold. The comment term carries over: it is what
brings calibration from 0.045 to 0.026, and on Latent Hatred's labels the likelihood is flat to slightly worse
away from MHS's sigma (seed 0 train NLL 0.5300 at sigma 1.26, 0.5310 at half, 0.5302 at one and a half times).

## The per-post reading

Each test post gets a profile (pool_mixture.profile): each type's P(yes), pbar, P(k of three say yes), P(majority
yes), and two parts of a single worker's vote variance pbar (1 - pbar): the spread between types,
sum_t pi_t (P_t - pbar)^2, and the part the post's workers share through the comment term, which is their votes'
correlation. The raw spread between types is largest near pbar = 0.5 whatever the post, so the shares are what
compare fairly across posts. Since pi is not identified, the reading is taken under MHS's shares with Latent
Hatred's shift; the fitted pool, all on the two outer types, inflates the type part to 0.13 or 0.14.

Under MHS's shares, which type a worker is accounts for 8% of a single vote's variance on the average test post, the
comment term shared with the post's other workers for 32%, and the worker's own coin for the remaining 60%. The
spread of P(yes) between types has a median of 0.11 (0.075 at the 10th percentile, 0.175 at the 90th). By stage-2
class, mean over the five seeds' test splits:

| Class | Test posts per seed | pbar | P(yes) by type, least ready to readiest | Type share | Shared share |
|---|---|---|---|---|---|
| threatening | 132 | 0.54 | 0.32 / 0.54 / 0.77 | 0.110 | 0.309 |
| irony | 157 | 0.53 | 0.32 / 0.54 / 0.74 | 0.097 | 0.323 |
| inferiority | 172 | 0.58 | 0.37 / 0.58 / 0.77 | 0.086 | 0.330 |
| white grievance | 301 | 0.48 | 0.30 / 0.47 / 0.69 | 0.084 | 0.331 |
| not hate | 2,818 | 0.29 | 0.15 / 0.27 / 0.50 | 0.080 | 0.317 |
| stereotypical | 229 | 0.56 | 0.38 / 0.56 / 0.75 | 0.078 | 0.333 |
| incitement | 253 | 0.51 | 0.36 / 0.51 / 0.68 | 0.064 | 0.341 |

The types part most on threatening, ironic and inferiority posts and least on incitement, in that order on every
seed under either pool; the readiest type says yes to a not-hate post with probability 0.50 on average, the least
ready 0.15. The order comes from the MHS types and the graphs alone, and nothing on Latent Hatred can check it.

## What this means for the plan

1. **A pool's type shares cannot be read from majority labels**, not because they are unidentified in principle
   (they are, to about 0.05 at Latent Hatred's size) but because the misfit of a 13-feature probit query is as
   large as the differences between types. Even on MHS, with the right types and the comment term, the mainstream
   type's share comes back at a third of its value.
2. **The MHS types do not span Latent Hatred's crowd.** As a basis for the label they lose 0.05 nats to the
   crowd's own query on the same features. The plan's centroid should come from Latent Hatred's own query.
3. **The comment term is the largest structure in the votes** and the one part that transfers: two raters of one
   comment correlate about 0.6 on the probit scale beyond the graph, and on a Latent Hatred post it carries about a
   third of a single vote's variance, against a twelfth for which type the worker is.
4. **The distribution over judges on a Latent Hatred post is an assumption carried from MHS**: computable, never
   scored there. Its evidence is MHS, where types beat one query by 0.012 to 0.013 nats per held-out rating
   (report/rater-types.md).

A version that keeps what holds: Latent Hatred's own query as the centroid (fitted with the majority-of-three
link and MHS's comment term, so it is a single worker's query and not the majority's), MHS's type offsets
(w_t - w_bar, b_t - b_bar) as the spread around it, and pi held at MHS's shares, stated as the assumption it is.
Its centroid would predict the label as well as the direct query by construction, and it keeps a per-post type
profile, with the caveat in point 4. Not yet built.
