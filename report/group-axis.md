# A rater term per target group

*experiments/joint_groups.py; numbers in results/exp5/joint_groups.json. Written 2026-12-30. D3CODE; the same term
on Wikipedia Talk's sample is in [wikitalk.md](wikitalk.md) section 5 (7.7% of its hostile edges run to a protected
group; the term is shrunk to nothing there too).*

## The question

[joint-d3code.md](joint-d3code.md) section 4: the population of D3CODE raters reweighted to each region reproduces
the region's offensive share on held-out comments at r = 0.99, except that raters from the Arab-culture and
Indian-sphere regions call comments about Muslims offensive about eleven points more often than the one rater axis
predicts. That is a second kind of rater difference, a sensitivity to one group, which an axis that scales every edge
by one number cannot hold. NEXT.md's item 3 asks for a rater term per target group, shrunk toward zero, and whether
it closes the miss.

## The model

The joint model of joint-rater-edges.md with the comment effect, D3CODE's rater columns and the priors chosen there
(lam_b 1, lam_z 300), plus one of three group terms over the 20 inventory nodes with the most hostile edges in the
corpus (other:individual, other:abstract_idea, addressee, other commenter, muslims, transgender people, political
groups, institutions, donald trump, conservatives, mainstream media, jewish people, liberals, christians, the
catholic church, gay people, justin trudeau, canada, leftists; edges at every other node carry no term):

| Arm | The term | Where it enters |
|---|---|---|
| offsets | g_j[group] = eps_g[j, group], a free offset per rater and group, precision lam_g | multiplies the edge's weight: w(h_e) exp(z_j . M h_e + g_j) |
| demog | g_j[group] = eps_g[j, group] + A_g d_j, the offset plus a read of the rater's 42 columns (age, gender, region, country, SES, moral foundations) | the same |
| additive | the demog arm's term | added to the utility for every edge at the group, mask x g_j, not multiplied by the weight |

The additive arm exists because of what D3CODE's edges are worth. For offensiveness the pool's per-edge weights are
near zero (coarse edges and no edges tie the learned weights; joint-d3code.md section 2), and a factor on a weight of
zero is zero: a rater's sensitivity to a group cannot show through a multiplicative term when the pool as a whole
weighs edges at that group at nothing. The additive form lets a group count for a rater whose pool does not weigh it.

lam_g was chosen on seed-0 validation for the offsets arm among 10, 30, 100 and 300 (10 worse; 30, 100 and 300
tied at 0.4836, so 30, the weakest of the tied priors) and reused for the other two arms, whose term is read mostly
from the demographics and so barely touched by the prior on the offsets. Five seeds, paired against the saved one-axis model with the comment effect (the bootstrap resamples comments
once for all seeds); and the regional check of joint-d3code.md, per region x comment stratum (random, jewish, christian, LGB, transgender,
muslim; 40 cells), the region's raters' predicted offensive share (MAP) against the observed one on held-out
comments.

## Results

Vote NLL per rating averaged per test comment, five seeds, paired against the one-axis model (0.492):

| Arm | Vote NLL | Paired difference against one axis [95%] | Region x stratum cells: r, MAE | Comments about Muslims, MAE over regions |
|---|---|---|---|---|
| one axis (joint-d3code.md) | 0.492 | | 0.884, 0.045 | 0.060 |
| offsets | 0.492 | -0.0000 [-0.0003, +0.0003] | 0.892, 0.044 | 0.059 |
| demog | 0.493 | +0.0009 [-0.0001, +0.0018] | 0.909, 0.043 | 0.050 |
| additive | 0.492 | +0.0002 [-0.0009, +0.0012] | 0.919, 0.041 | 0.050 |

The miss itself, predicted against observed offensive share on held-out comments about Muslims, averaged over seeds:

| Region's raters | Observed | One axis | offsets | demog | additive |
|---|---|---|---|---|---|
| Arab Culture | 0.615 | 0.494 | 0.495 | 0.531 | 0.544 |
| Indian Cultural Sphere | 0.531 | 0.436 | 0.439 | 0.463 | 0.468 |
| Latin America | 0.524 | 0.477 | 0.479 | 0.485 | 0.480 |
| Western Europe | 0.486 | 0.405 | 0.408 | 0.413 | 0.402 |
| North America | 0.435 | 0.404 | 0.404 | 0.406 | 0.393 |
| Sub Saharan Africa | 0.428 | 0.450 | 0.453 | 0.447 | 0.428 |
| Oceania | 0.406 | 0.358 | 0.361 | 0.362 | 0.358 |
| Sinosphere | 0.316 | 0.331 | 0.336 | 0.330 | 0.320 |

The per-rater offsets are shrunk to nothing (sd 0.02 across raters in the offsets arm): at 24 training ratings per
rater there is no information to place a rater on twenty groups beside an axis and a threshold. The demographics'
read of the term does move the regions that missed, Arab Culture by 3.7 points and the Indian sphere by 2.7, out
of misses of 12 and 10; the additive form moves Arab Culture by 5.0 and tightens the whole table of cells (r 0.884 to
0.919), and costs nothing in likelihood. None of the three improves the vote likelihood; the demog arm is slightly
worse (four seeds of five).

## Reading

1. **The per-rater group term is not identifiable at D3CODE's depth**, and a demographic read of it, the natural
   fallback, recovers a third to two fifths of the regional miss on comments about Muslims without improving a single
   vote's likelihood: the miss is real and regional, and small against the per-vote noise.
2. **The multiplicative form is the wrong one where the pool weighs edges at nothing.** The additive term was
   needed to move the cells at all on D3CODE. On MHS, where edges carry the reading, the multiplicative form is the
   natural one; the choice is a property of the question, as the edge weights are.
3. **What this says about the claim** ([one-graph-many-readers.md](one-graph-many-readers.md), refutation 2 in
   small): the one dimension the axis misses on D3CODE can be written as a reader-side term over the one graph,
   and writing it so improves the regional verdicts a little, so the graph does not need redrawing for it. But the
   depth to fit it per rater is not there; the Wikipedia Talk sample (150 ratings per core worker) is where a
   per-rater group term could be fitted, if its targets include groups.

## What is open

- Run 2026-12-30 on the Wikipedia Talk sample ([wikitalk.md](wikitalk.md) section 5): the offsets and additive
  arms over the 12 protected-group nodes, five seeds, within 0.001 nats of one axis on toxicity, attack and
  aggression. The coverage, not the depth, is the limit there: 3% of a worker's ratings.
- A corpus whose hostile edges run to groups at Wikipedia Talk's depth per rater, which does not exist among the
  per-rater releases surveyed in per-rater-datasets.md.
- A low-rank version (rater embedding x group embedding) in place of the free (rater, group) matrix, which the
  depth here could not have supported either.
