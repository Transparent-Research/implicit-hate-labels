# Rater ideology and which edges count

*Result of experiments/judge_ideology.py on all 52,577 Measuring Hate Speech ratings of the 3,417 graphed
comments (7,912 raters). Written 2026-12-21. Numbers: results/exp3/judge_ideology_mhs_v8_raters_all_{rating,comment}.json.*

## Findings

A rater's ideology changes which features of a comment count toward "hate speech". The effect is real
(it survives a permutation test on two different training splits) and small (it moves held-out likelihood
by 0.0003 nats per rating). The terms below are per step toward liberal on a seven-step scale from
extremely conservative (-3) to extremely liberal (+3), in probit units, with the model's shared weight `w`
for scale. Two fits, one per holdout (different training rows), agree on every sign.

| Feature | w (shared) | per step toward liberal, rating holdout | comment holdout | Reading |
|---|---|---|---|---|
| protected group, implied with deniability | +0.02 | **+0.054** (se 0.018, z 3.0) | **+0.062** (z 3.4) | Liberal raters count deniable implied hostility toward a protected group as hate; conservative raters do not. Over the whole scale the weight runs from about -0.15 to +0.20. |
| political extremism (dimension) | +0.01 / +0.14 | **+0.080** (z 2.5) | **+0.096** (z 3.0) | Liberal raters count extremism toward hate; conservative raters count it slightly against. |
| hostility toward an institution | -0.20 / -0.29 | **-0.083** (z -2.8) | **-0.121** (z -4.2) | Hostility toward an institution counts *against* hate for everyone, and more so the more liberal the rater (about -0.65 at the liberal end, near 0 at the conservative end). |
| hostility toward an abstract idea | -0.23 / -0.21 | **-0.050** (z -2.5) | **-0.070** (z -2.8) | Same pattern as institutions. |
| mildest harm pathway (dimension) | +0.62 / +0.49 | **-0.136** (z -2.2) | **-0.169** (z -2.4) | Conservative raters weigh the mildest harm pathway more than liberal raters do. |
| protected group, stated | +0.04 | +0.031 (z 1.8) | +0.046 (z 2.6) | Weak: liberal raters weigh stated hostility a little more. |
| criminal category ("illegals") | -0.19 / -0.42 | +0.010 (z 0.3) | +0.010 (z 0.2) | **No ideological gradient.** Hostility toward criminal categories counts against hate for raters of every ideology. The two-type split on this edge from the mixture (PR #3) is not ideology. |

Ideology main effects are small: extremely conservative raters say "hate" slightly more readily (+0.09 to
+0.14 probit), extremely liberal raters slightly less (-0.07 to -0.08). Gender, white and Black show no
feature interactions; women say yes slightly more readily than men (+0.05 against -0.05).

## Refit on every graphed comment (2026-12-22)

*results/exp3/judge_ideology_mhs_v8_all_all_{rating,comment}.json: 75,948 ratings of 10,417 comments by the same
7,912 raters, after the routed rounds added 7,000 comments with three or more raters.*

Every sign holds, the magnitudes are close, and the standard errors fall by a quarter. Per step toward liberal,
probit units, held-out ratings / held-out comments:

| Feature | 3,417 comments: gamma (z) | 10,417 comments: gamma (z) |
|---|---|---|
| Deniable implied hostility toward a protected group | +0.054 (3.0) / +0.062 (3.4) | +0.041 (3.2) / +0.039 (3.1) |
| Political extremism | +0.080 (2.6) / +0.096 (3.0) | +0.067 (2.9) / +0.063 (2.7) |
| Hostility toward institutions | -0.083 (-2.8) / -0.121 (-4.2) | -0.047 (-2.6) / -0.064 (-3.6) |
| Hostility toward abstract ideas | -0.050 (-2.5) / -0.070 (-2.8) | -0.035 (-2.4) / -0.039 (-2.3) |
| Mildest harm pathway | -0.136 (-2.2) / -0.169 (-2.4) | -0.103 (-2.3) / -0.107 (-2.2) |
| Stated hostility toward a protected group | +0.031 (1.8) / +0.046 (2.6) | +0.025 (2.0) / +0.031 (2.4) |
| Hostility toward criminal categories | +0.010 (0.3) / +0.010 (0.2) | -0.007 (-0.3) / +0.008 (0.3) |

The permutation null (ideology shuffled across raters, twenty refits) reaches neither the observed largest |z| nor
the observed validation gain in any refit, on either holdout; in the first fit two of twenty nulls had matched the
validation gain under the comment holdout. The gain itself is still small: the spectrum terms improve held-out
ratings by 0.0011 nats per rating (0.00025 before) and held-out comments by 0.0005 on validation, while on the
comment holdout's test rows they are 0.0007 worse, so the terms are identified but do not yet predict new
comments. The comment-level contrast now rests on 10,417 comments rather than the 70 linking ones alone, since
every routed comment has several raters of different ideologies; that is what tightened the errors.

## How the terms are identified, and what that limits

Every comment has its own effect in the model, so an ideology x feature term is identified only by raters
of different ideologies rating the same comment: it asks whether, on comments with that feature, the
liberal-conservative gap differs from the gap elsewhere. Four fifths of the ratings are on the 70 linking
comments (each rated by hundreds of raters of every ideology), so most of the contrast comes from them, and
a feature that few linking comments carry rests on few comments: institutions are on 5, abstract ideas on
9, deniable implied protected-group edges on 17, extremism on 26, criminal categories on 4.

Two checks bear on that:

- A free ideology slope per comment (3,417 extra parameters, shrunk) fits validation as well as the 13
  feature terms or slightly better (0.2911 against 0.2914, rating holdout). Across the 70 linking comments
  the free slopes correlate 0.6 with the slopes the features predict. So the features capture a good part,
  not all, of how comments split raters by ideology.
- On held-out comments the ideology x feature terms do not improve prediction at all (test 0.4916 without,
  0.4934 to 0.4956 with). They describe how ideology acts on the comments we have; they do not yet transfer
  to new posts. More linking-style comments, rated across ideologies, is what would change that: the
  question is starved of comments, not raters.

## Model

One probit over every rating, P(yes) = Phi(w,x_i + b + c_i + a_j + a_g + s_g (gamma,x_i)), with x_i the 13
compact graph features of comment i, c_i a comment effect and a_j a rater intercept (both L2-shrunk, the
penalties chosen on validation), a_g an ideology main effect, s_g the rater's ideology score and gamma the
ideology x feature terms. Fitted by L-BFGS (ihl.judge_pooled); standard errors from the penalized Hessian.
A categorical version (one deviation per ideology level and feature, 104 terms) never beats the
one-parameter-per-feature spectrum on validation, so the effect is monotone in ideology as far as the data
show.

Held-out ratings of seen comments (one validation and one test rating per rater), test NLL per rating:
base rate 0.696; graph query 0.390; + comment effect 0.311; + rater intercept 0.298; + ideology main effect
0.298; + ideology x feature 0.298 (validation 0.2917 -> 0.2914). Permutation null (ideology shuffled across
raters, 20 times): no shuffle reaches the observed largest |z| (3.0 and 4.2) on either split; the validation
gain is beaten by 0 of 20 shuffles on the rating holdout and 2 of 20 on the comment holdout.

Reproduce:

    uv run python experiments/judge_ideology.py --campaign mhs_v8_raters --holdout rating
    uv run python experiments/judge_ideology.py --campaign mhs_v8_raters --holdout comment
