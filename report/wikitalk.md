# Wikipedia Talk: the reader at depth

*experiments/joint_wikitalk.py (ihl.wikitalk, experiments/wikitalk_graph.py for the sample and its graphs); numbers
in results/exp5/joint_wikitalk.json. Written 2026-12-30.*

## The question

Every judge-side result in this repository was read from raters with a dozen or two ratings each: Measuring Hate
Speech averages 17 per rater, D3CODE 24. At that depth the joint model finds a threshold and one axis per rater and
nothing more, and [one-graph-many-readers.md](one-graph-many-readers.md) says so with the caveat that a threshold and
one axis "may be all the data can show". NEXT.md's item 2 asks the question where the data could show more:
Wikipedia Talk Labels (Wulczyn, Thain and Dixon, WWW 2017; CC0), where a worker's median is 428 toxicity ratings
and 242 attack ratings. Three questions:

1. With hundreds of ratings per worker, does a second, fourth or eighth rater dimension improve held-out ratings
   over one axis and a threshold? If each added dimension kept improving them, the judge would not be an axis
   position and a threshold (refutation 2 of the claim report).
2. Does a worker's rater transformation carry from one question to another inside one pool: fitted on the attack
   question, frozen, does it read the same worker's aggression ratings on the same comments?
3. Does the per-rater term for a target group ([group-axis.md](group-axis.md)), unidentifiable on D3CODE, become
   identifiable at this depth, if the corpus has the group coverage?

Incivility on a talk page is not hate speech. The graph was drawn with the same v8 prompt as the other corpora and
the hostile edges run mostly to individual editors and to Wikipedia itself (section 1); the questions here are about
readers, not about hate.

## 1. The sample, the graphs, and what the worker ids are

The nine figshare files hold 159,686 toxicity comments (1,598,289 ratings, 4,301 workers; a score from -2 to 2 and a
flag) and, on a disjoint set of 115,864 comments, personal attack (binary) and aggression (-3 to 3), each attack
rating paired with an aggression rating by the same worker on the same comment (1,365,217 each). Graphing all of it
would cost about USD 3,200 notional on the subscription lane, so the sample concentrates ratings: the 500 worker ids
with the most ratings over the two corpora were taken as core, and the 14,000 toxicity comments and 6,000 attack
comments (at most 1,500 characters) with the most core ratings were graphed (19,991 graphs; 9 comments failed and
are dropped). Hostile-edge target names the MHS inventory had not seen were placed on it by the node-map pass of
[relation-embeddings.md](relation-embeddings.md) (2,131 names, 56 packs); 63 to 67% of hostile edges land on an
inventory node.

| Task | Comments | Ratings | Workers | Median ratings per worker | Workers with 100+ | Share of ratings by those workers | Vote share | Hostile edges on a node |
|---|---|---|---|---|---|---|---|---|
| toxicity (toxic at score <= -1) | 13,998 | 142,660 | 2,880 | 13 | 579 | 0.70 | 0.156 | 0.63 |
| attack (the flag) | 5,993 | 143,699 | 2,921 | 21 | 523 | 0.60 | 0.220 | 0.67 |
| aggression (aggressive at score <= -1) | 5,993 | 143,699 | 2,921 | 21 | 523 | 0.60 | 0.239 | 0.67 |

**The worker ids do not link the two corpora.** The sample was drawn, and the first fits run, on the reading that
the same 4,053 workers rated both corpora: the attack files number their workers 0 to 4,052 and the toxicity files
0 to 4,300, so every attack id appears in the toxicity file. The numbers are not the same people. Among the 1,858 ids
with a survey in both, gender agrees 54% of the time, age group 39% and education 26%, chance for those columns. A
worker's leniency (yes rate against the comment mean over the training ratings) correlates 0.84 between two random
halves of their toxicity ratings and 0.81 between their attack and aggression ratings, and -0.01 between toxicity and
attack over the 728 ids with 20 or more ratings in both (-0.11 over the 152 with 100 or more). The first-pass
cross-question test, toxicity raters frozen into the attack model, had come out at r = 0.05 for the thresholds and
0.00 for the axis; that was the correlation between unrelated people. The test that the corpus allows is attack to
aggression, the same worker answering two questions on the same comment, and that is what section 3 runs. Each
corpus now has its own worker index (ihl.wikitalk's module doc records the check).

**Coverage of groups.** Of 14,463 hostile own edges, 10,173 run to an individual (an editor, usually the addressee),
1,478 to an institution (1,043 of them Wikipedia itself), 1,108 to an abstract idea, and 1,115 (7.7%) to a protected
group: gay people and gay men (304), Jewish people (94), Black people (75), Europeans (62), people with intellectual
disabilities (55), Muslims (42), women (37), and a tail. 9.7% of toxicity comments and 12.3% of attack comments carry
a hostile edge at a group-typed node. A core worker with 150 ratings sees about ten comments with a protected-group
edge, spread over a dozen groups.

## 2. How many rater dimensions

The joint model of [joint-rater-edges.md](joint-rater-edges.md) with the comment effect (a shared draw per comment,
its sd from the graph features), the edges on the MHS inventory through the relation PCA, the worker's survey
columns (18: gender, English as a first language, age group, education, no survey), and K rater dimensions: K = 0
is no rater term at all (no threshold, no axis, no demographics), K = 1 the one-axis model of every other report,
K = 2, 4 and 8 add dimensions to the axis. On the attack corpus the other question's rating of the same (comment,
worker) pair enters as the auxiliary item at weight 0.5, as the survey items do on MHS; the cross-question test of
section 3 fits its models without it. Protocol as everywhere: 70/10/20 by comment within the task's sample, five
seeds, test comments with three or more raters, vote NLL per rating averaged per comment with the comment's votes
scored together.

Two things had to change for the corpus. The ordered probit's cutpoints start at the normal quantiles of the
training level frequencies (JointModel.init_cuts): from the default spread, the seven-level aggression scale with
two thirds of its ratings on one level spent its first dozen epochs moving the cutpoints alone, and early stopping
left a third of the first-pass fits there. And the priors were chosen again (sweep subcommand; validation vote NLL
averaged over the five seeds' splits, lam_b for the one-axis model first, then lam_z per K): MHS's lam_b 10 was
chosen at 17 ratings per rater, and the right value here differs by task, 100 for toxicity (10 costs 0.010 nats on
validation) and 3 for attack and aggression (on attack 10 costs 0.002 and 100 costs 0.012; on aggression 0.000 and
0.005). lam_z came out between 30 and 1,000, flat within 0.0015 over the top two candidates for every K. A choice on
seed 0 alone, tried first, left the toxicity one-axis model at lam_z 100, where its test NLL ran from 0.260 to
0.278 over the seeds (sd 0.007 against 0.002 to 0.003 for every other model); the five-seed average is the protocol
reported.

Test vote NLL, mean of five seeds, and the paired difference against K = 1 (per-comment differences pooled over
seeds, bootstrap over comments):

| K | toxicity | against K = 1 | attack | against K = 1 | aggression | against K = 1 |
|---|---|---|---|---|---|---|
| 0 (no rater term) | 0.2649 | +0.0019 [+0.0011, +0.0028] | 0.2949 | +0.0397 [+0.0379, +0.0415] | 0.3147 | +0.0268 [+0.0250, +0.0285] |
| 1 (threshold and one axis) | **0.2630** | | 0.2552 | | 0.2879 | |
| 2 | 0.2630 | +0.0000 [-0.0007, +0.0007] | **0.2550** | -0.0003 [-0.0009, +0.0004] | 0.2877 | -0.0002 [-0.0011, +0.0008] |
| 4 | 0.2634 | +0.0004 [-0.0002, +0.0011] | 0.2563 | +0.0011 [+0.0002, +0.0023] | 0.2882 | +0.0003 [-0.0006, +0.0013] |
| 8 | 0.2630 | +0.0000 [-0.0007, +0.0007] | 0.2563 | +0.0011 [+0.0002, +0.0019] | **0.2876** | -0.0003 [-0.0012, +0.0007] |

Rating AUC moves the same way (toxicity 0.860 to 0.862 across K; attack 0.897 to 0.898; aggression 0.879 to 0.881),
and the Spearman of the comment's mean utility with the mean score 0.67 to 0.68, 0.74 to 0.75, 0.77 to 0.78.

The first dimension and the threshold are worth 0.040 nats on attack and 0.027 on aggression, above their 0.023 to
0.027 on MHS (a threshold 0.021, the axis 0.002 to 0.006), and 0.002 on toxicity. Every dimension after the first is worth nothing: the widest interval
over the nine comparisons is 0.002 nats, and the two that exclude zero (K = 4 and 8 on attack) are on the wrong
side. This is with 579 toxicity workers and 523 attack workers at 100 or more ratings each holding 60 to 70% of the
ratings, and with lam_z chosen per K on validation, so the extra dimensions were given the depth and the freedom to
show. They did not.

Without the auxiliary item (the other question's rating of the same pair at weight 0.5), fitted to one question's
ratings alone: attack is better off (0.2473 against 0.2552 for the one-axis model, -0.0079 [-0.0091, -0.0067]) and
aggression worse off (0.2975 against 0.2879, +0.0096 [+0.0089, +0.0104]); the binary flag helps the seven-level
score and the score hurts the flag. The dimension question comes out the same: against the single-question one-axis
model, K = 2 is +0.0001 [-0.0010, +0.0010] on attack and -0.0018 [-0.0028, -0.0007] on aggression, K = 4 +0.0011
and -0.0008, K = 8 +0.0016 and -0.0004. The largest gain from any extra dimension anywhere in this report is 0.002
nats, on aggression alone, against 0.027 for the first.

Toxicity is the odd task: 0.002 nats for the whole rater side where attack gets 0.040. The toxicity comments carry
ten ratings each against twenty-four for attack, the vote is an interior cut of a five-level scale (score <= -1) at
a 16% yes share, and the workers' leniency is as reliable as on attack (split-half 0.84); the threshold a worker
applies to "toxic" varies less between workers, relative to the comment-to-comment variation, than the threshold for
"a personal attack" does. Section 4 shows where the little there is comes from.

## 3. The cross-question test: attack to aggression

The one-axis model fitted on one question's ratings alone (no auxiliary item: the source model never sees the
destination question's labels), its rater parameters (eps_z, eps_b and the survey weights A and c) copied into the
model for the other question and frozen while the comment side is fitted, against free raters fitted the same way
and against no raters. The two questions were answered by the same worker on the same comment, so the pool, the
comments, and the split by seed are identical; only the question differs. (A first version of this test used the
main tables' models, whose auxiliary item is the other question: the frozen parameters had been trained on the
destination labels, and the correlations came out above 0.9. Those numbers measured shared supervision and are
not reported.)

| Model for | Frozen raters from the other question | Free raters | No raters | Share of the gain carried |
|---|---|---|---|---|
| aggression | 0.2831 (from attack) | 0.2975 | 0.3167 | 1.75 |
| attack | 0.2839 (from aggression) | 0.2473 | 0.2945 | 0.22 |

The transfer is asymmetric. The attack question's rater parameters read the aggression ratings better than the
parameters fitted to the aggression ratings themselves, by 0.014 nats: the binary flag identifies a worker's
threshold and axis more cleanly than the seven-level score (section 2 found the same in the auxiliary item, which
helps aggression by 0.010 and hurts attack by 0.008). The aggression question's parameters carry a fifth of the gain
to attack. The parameters fitted independently on the two questions correlate, over the 1,249 to 1,280 workers with
20 or more training ratings on both (five seeds): thresholds r 0.37 to 0.40 (Spearman 0.43 to 0.47), axis positions
r 0.60 to 0.66; over the 281 to 288 workers with 100 or more, thresholds r 0.32 to 0.38 and axes 0.53 to 0.63,
no higher with depth. For comparison, a worker's raw leniency on the two questions correlates 0.81 (section 1),
and a worker's leniency between two halves of their toxicity ratings 0.84. A worker's threshold for "a personal
attack" and for "aggressive" are related but not the same number, and the axis carries better than the threshold.
The worker's transformation of the graph is partly the worker's and partly the question's; the attack question's
version of it is the better estimate of both. (The test the corpus looked to allow, toxicity to attack, is not
possible: section 1.)

## 4. The gain by depth

Each rater model against no raters by the worker's depth: the test ratings binned by the worker's number of training
ratings on that seed, each vote scored alone (the comment's draw integrated out), the NLL per rating in the bin and
the paired difference against K = 0, rating-weighted like the NLLs, with a bootstrap over comments (every rating of
a comment shares its multiplicity) pooled over seeds.

| Task | Worker's training ratings | Workers per seed | Test ratings per seed | No raters | K = 1 | K = 2 | K = 8 |
|---|---|---|---|---|---|---|---|
| toxicity | under 20 | 1,187 | 2,940 | 0.287 | -0.002 [-0.005, +0.001] | -0.003 | -0.003 |
| | 20 to 99 | 711 | 11,024 | 0.307 | -0.007 [-0.009, -0.005] | -0.007 | -0.006 |
| | 100 or more | 358 | 14,581 | 0.279 | +0.000 [-0.002, +0.002] | +0.001 | -0.001 |
| attack | under 20 | 1,020 | 2,760 | 0.363 | -0.042 [-0.050, -0.035] | -0.041 | -0.041 |
| | 20 to 99 | 984 | 14,577 | 0.395 | -0.050 [-0.055, -0.046] | -0.051 | -0.052 |
| | 100 or more | 285 | 11,550 | 0.323 | -0.030 [-0.034, -0.027] | -0.031 | -0.029 |
| aggression | under 20 | 1,020 | 2,760 | 0.387 | -0.022 [-0.029, -0.014] | -0.021 | -0.023 |
| | 20 to 99 | 984 | 14,577 | 0.414 | -0.036 [-0.040, -0.032] | -0.032 | -0.036 |
| | 100 or more | 285 | 11,550 | 0.349 | -0.019 [-0.023, -0.016] | -0.017 | -0.019 |

The rater side is worth the least for the deepest workers, on every task: on attack 0.050 nats for workers with
20 to 99 training ratings and 0.042 under 20 (where the survey columns do most of the work), against 0.030 at 100
or more; on aggression 0.036 and 0.022 against 0.019. That is the opposite of what a judge with more to them than an
axis and a threshold would show: the workers whose parameters are best identified are the ones the parameters help
least. The deep workers are the ones whose ratings the no-rater model already predicts best (0.323 against 0.395
for the middle bin on attack), and the rater term has less to correct; they are also, being the workers who did
most of the work, closer to the pool the comment side is fitted to. On toxicity the deepest workers gain nothing
from any rater model, the middle bin 0.007, and K = 8 is not distinguishable from K = 1 in any bin.

## 5. The group term at depth

[group-axis.md](group-axis.md)'s per-rater term over the 12 protected-group nodes with the most hostile edges (gay
people, gay men, Jewish people, Black people, Europeans, people with intellectual disabilities, Muslims, women, and
four more; 475 edges in the toxicity sample, 294 in attack), lam_g 30, in the two forms that question left open:
free (rater, group) offsets as a factor on the edge weight, and the additive form read from the survey columns.
Paired against K = 1 over five seeds:

| Arm | toxicity | attack | aggression |
|---|---|---|---|
| offsets (factor) | +0.0000 [+0.0000, +0.0000] | -0.0001 [-0.0003, +0.0002] | +0.0002 [-0.0001, +0.0004] |
| additive, from demographics | -0.0000 [-0.0007, +0.0007] | +0.0002 [-0.0005, +0.0010] | +0.0006 [-0.0001, +0.0013] |

The free offsets are shrunk to nothing here as on D3CODE: depth per worker does not help when the edges a worker
would have to be sensitive to are 3% of the ratings they gave, spread over a dozen groups. The additive demographic
read, which moved D3CODE's regional cells, has nothing to read from here: gender, first language, age and education
do not carry a sensitivity to any of these groups that the one axis misses. The corpus answers the coverage question
(section 1) rather than the modeling one; a corpus where the hostile edges run to groups, with this depth per rater,
has not been labeled.

## Reading

1. **A judge is a threshold and one axis, at depth too.** The claim report's second refutation said that if, with
   hundreds of ratings per rater, each added dimension kept improving held-out ratings, the judge would not be an
   axis position and a threshold. With 500 to 600 workers at 100 or more ratings, and the prior on the extra
   dimensions chosen to let them show, K = 2, 4 and 8 are within 0.002 nats of K = 1 on three questions, with and
   without the auxiliary item, and the deepest workers gain the least from any rater term. What the extra
   dimensions might have carried, a sensitivity to a group, has nothing to be fitted to on this corpus (3% of a
   worker's ratings) and nothing to be read from in the survey columns. The refutation did not happen; the caveat in
   the earlier reports, that one axis "may be all the data can show", can be dropped for this corpus, and the
   question moves to a corpus where the targets are groups.
2. **The transformation is partly the worker's and partly the question's.** Fitted to "is this a personal attack"
   alone, a worker's threshold and axis read the same worker's "how aggressive is this" better than parameters fitted
   to that question (1.75 of the gain carried); fitted to aggression, they carry a fifth of the gain to attack; the
   independently fitted thresholds correlate 0.4 and the axes 0.6, no higher for the deepest workers. Between pools
   (MHS to D3CODE, joint-d3code.md) the parameters did not carry and the graph did; within a pool, across two
   questions this close, they carry in part, the axis better than the threshold, and the cleaner question's estimate
   serves both. The claim's reader side, "an axis position and a threshold per judge", is a statement about the
   judge answering a question, not about the judge alone.
3. **The corpus's premise failed and the depth remains.** The worker ids do not link the two corpora, so the
   toxicity-to-attack test is not available on any sample of this corpus, and the first-pass cross-question numbers
   (r 0.05) were a correlation between strangers. The per-corpus depth that the sample bought (70% of toxicity
   ratings and 60% of attack ratings from workers with 100 or more) is what the first two readings rest on.
4. **The priors are the corpus's, not the model's.** lam_b 10 fitted MHS's 17-rating raters and cost 0.010 nats on
   toxicity, where the deep workers' thresholds need more shrinkage, not less, and 0.002 on attack, where they need
   less. A prior chosen on one seed's validation left the one-axis model varying by 0.018 nats across seeds; the
   five-seed average is the protocol reported, and should be the protocol for any new corpus.
