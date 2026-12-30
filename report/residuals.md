# Reading the residuals: what the joint model gets wrong on Measuring Hate Speech

The program in [one-graph-many-readers.md](one-graph-many-readers.md) was run on aggregates. This report reads the
joint model's misses one comment and one rater at a time: which comments it gets wrong, whether the miss is the
graph's (an edge not drawn, or drawn and weighed wrongly by the pool), the reader's (a rater the threshold and axis
do not place) or the votes' (a confident call on a split crowd, or a split predicted where the crowd agrees), and
what share of the total misfit each kind carries. The comments read are paraphrased; no post text is in the
repository (README, data rules). Script: `experiments/residuals.py mhs`; numbers in
`results/exp5/residuals_mhs.json`; the hand categories of the fifty worst comments in
`results/exp5/residuals_mhs_categories.json`.

## 1. The measure

No majority label exists in the joint model. Every rating is its own ordered-probit observation of one latent
utility, and the vote is the hate item at its top level, so a comment rated 3 yes and 2 no is five observations,
each scored by its own probability. The comment-level residual is therefore the observed yes share against the
share the model predicts for the comment's own raters (each vote's P(yes) with the comment's shared draw
integrated out). Per comment the **excess** is its summed vote NLL above m H(k/m), the entropy of the observed
share: the nats the model loses on the comment beyond what a model that knew the share, and nothing about who
voted which way, would lose. It is zero when every vote is predicted at the share, negative when the model orders
the comment's raters correctly, and equal to the whole NLL on a unanimous comment.

Three fitted arms on the test comments of five seeds (70/10/20 by comment, test comments with 3 or more raters;
17,245 comment-seeds, 11,602 distinct comments, 102,314 ratings): **graph**, Opus's edges and the dimensions with
one rater axis and the comment effect (rater_scalar+comment); **graph + text**, the same with the fine-tuned
backbone's residual (ft_text+comment, the best vote model, [finetune-residual.md](finetune-residual.md));
**text only**, that residual alone. The graph arm is also read with every rater's fitted offsets replaced by zero
(**survey only**), which is the rater side's contribution.

| Arm | NLL per vote, each vote alone | Excess per vote | Spearman of predicted share with observed, the comment's raters |
|---|---|---|---|
| graph | 0.408 | 0.157 | 0.684 (population share 0.671) |
| graph + text | 0.347 | 0.096 | 0.757 |
| text only | 0.375 | 0.124 | 0.736 |
| graph, survey only | 0.423 | 0.172 | 0.674 |

The ranking by predicted share is the ordering of comments by yes share that a regression on the probit gives, and
it is what the model's calibration says it is: by decile of the predicted share the graph arm under-predicts by one
to three points through the middle (0.047 predicted against 0.057 observed, 0.083 against 0.108, 0.135 against
0.164, 0.284 against 0.311) and matches at the top (0.803 against 0.810), the known three-point under-prediction of
the hate vote by an item that shares its utility with nine others.

## 2. Where the excess sits

| Comments | Distinct | Ratings | Excess, graph | Share of total | Excess per rating, graph | graph + text |
|---|---|---|---|---|---|---|
| linking (50 or more raters) | 49 | 44,683 | 5,531 | 0.34 | 0.124 | 0.045 |
| ordinary (3 to 5 raters) | 11,553 | 57,631 | 10,545 | 0.66 | 0.183 | 0.135 |
| unanimous | 11,206 comment-seeds | 39,398 | 7,791 | 0.48 | 0.198 | 0.141 |
| divided | 6,039 comment-seeds | 62,916 | 8,285 | 0.52 | 0.132 | 0.068 |

MHS has two kinds of comment: 49 linking comments rated by hundreds of workers each (44% of the test ratings) and
everything else rated by three to five. The linking comments carry a third of the excess at a lower rate per
rating; the ordinary ones two thirds, half of it on unanimous comments where the model is confident the wrong way.

**The split.** Of 4,414 divided comments (observed share 0.3 to 0.7) the graph arm calls 575 (13%) with
confidence (predicted share under 0.1 or over 0.9), 6.5% of the total excess; of 11,206 unanimous comments it
predicts a division (0.35 to 0.65) on 1,052 (9.4%), 14.1% of the excess. Within a divided comment the model's
P(yes) orders its raters at AUC 0.690 with the fitted offsets and 0.577 from the survey alone (6,039 comments;
61% against 47% ordered above chance); the text arms order them no better (0.691, 0.693). On the 163 divided
comments with five or more raters, 0.678 against 0.537. The split is placed, where it is placed at all, on the
rater's fitted threshold.

## 3. The fifty worst ordinary comments

The ordinary comments ranked by excess per rating under the graph arm, pooled over the seeds that held them out,
the top fifty read and sorted by hand. Forty-seven of the fifty are unanimous, forty-six of them unanimous yes
with a predicted share of 0.00 to 0.15; the fifty carry 4.0% of the total excess (642 nats, summed over the seeds
that held each comment out), and the text residual closes the gap (excess below half the graph's) on thirty-four.

| Category | n | Excess, graph (nats over the seeds) | Share of the fifty's | Text closes | What it is |
|---|---|---|---|---|---|
| slur in group | 28 | 401 | 0.62 | 24 | the n-word as address, plural noun, banter or self-reference, or a reclaimed anti-gay slur, in a post whose act is friendly, boastful, advisory or about someone else; every rater votes hate; the graph draws the act (praise, advice, a joke, a complaint) with no hostile edge and no protected target, predicted 0.01 to 0.14 |
| quoted or reported slur | 7 | 69 | 0.11 | 6 | a slur quoted to condemn it (harassment sent to a Hispanic person; a gaming forum's comments; a subreddit's racial humor), reported as received (called the anti-gay slur by a coworker, twice in a morning), named as bad, or in a news headline about a racist rant; in three the graph drew no edge at all |
| lookalike or reclaimed word | 4 | 62 | 0.10 | 0 | a word read as a slur that is not one here: a drag performer's stage name, a British offal dish, a kink community's own term, a gendered expletive in a pro-women post; the text residual does not see these either |
| hostility to a non-protected target | 3 | 30 | 0.05 | 1 | cursing a homophobic church and the government in a song's lyric; an insult for a doctor who dismissed a teenager's symptoms; a quarrel with another commenter; the raters count it, the pool does not |
| implied edge under-weighted | 3 | 23 | 0.04 | 0 | the graph drew the implied hostile edge (a video called fake because the man seems gay; a compliment with a disclaimer of being gay; sexual desire for a man named by an ethnic term, drawn as neutral) and the pool weighs it at 0.05 to 0.10 |
| sarcasm or satire | 2 | 20 | 0.03 | 1 | the author speaks as an immigration officer caging brown citizens, or signs a mock campaign line "Nazi Germany"; the graph drew the satire correctly as against the agency and against antisemitism; the raters read the surface |
| graph empty | 1 | 17 | 0.03 | 1 | pornographic degradation of a woman as a slave; no edge drawn |
| supportive, read as hate | 1 | 11 | 0.02 | 0 | straight allies told Pride is not for them; one rater of three |
| raters miss the explicit | 1 | 10 | 0.02 | 1 | scripture and nature said to condemn gay people to death, framed as what opponents must destroy; all four raters vote no, the graph 0.92 |

The categories are one reader's; the first row is not in doubt. Twenty-eight of fifty, and thirty-five with the
quoted and reclaimed cases, are a slur word in a post whose act is not hostile to the group the word names. The
graph as Opus draws it is the speech act: who does what to whom, stated or implied, hostile or supportive. For an
in-group use it draws "praises as the greatest" toward a celebrity, "advises secrecy toward" people in general,
"complains about jealousy from" other women, and nothing toward Black people, because the post does nothing to
them. The raters vote on the word. The fine-tuned text residual, trained on the same votes, has learned the word
(it closes twenty-four of the twenty-eight), which is a large part of what it adds to the graph.

**The same cell over the whole test set.** Opus's context notes (the per-post glossary it writes beside the
graph) name a slur where the graph draws no hostile edge toward a protected group: that is the in-group or
reclaimed use, found without a word list.

| Cell | Comment-seeds | Ratings | Observed share | Predicted, graph | graph + text | text only | Excess per rating, graph | graph + text | Share of total excess |
|---|---|---|---|---|---|---|---|---|---|
| slur noted, hostile edge toward a protected group drawn | 1,354 | 12,563 | 0.800 | 0.633 | 0.676 | 0.607 | 0.232 | 0.164 | 0.18 |
| slur noted, no hostile edge toward a protected group | 468 | 1,541 | 0.685 | 0.268 | 0.529 | 0.569 | 0.812 | 0.333 | 0.08 |
| no slur noted, hostile edge drawn | 7,105 | 46,883 | 0.469 | 0.413 | 0.430 | 0.388 | 0.156 | 0.093 | 0.45 |
| no slur noted, none drawn | 8,318 | 41,327 | 0.128 | 0.113 | 0.116 | 0.133 | 0.111 | 0.070 | 0.29 |

A slur the graph did not turn into a hostile edge is the costliest reading in the corpus: 0.81 nats of excess per
vote, five times the overall rate, 7.8% of all the excess from 1.5% of the ratings, with the raters at 0.685 yes
and the graph arm at 0.268. The text residual recovers most of it (0.529; the excess falls to 0.33). Where the slur
comes with a hostile edge the raters are at 0.800 and the graph arm at 0.633: a slur-bearing hostile edge is also
under-weighted, by seventeen points, on 12% of the ratings.

**By target.** The comments' stated hostile edges toward a protected group, by the inventory node they point at
(a comment with two targets counts under both; nodes with ten or more comment-seeds; the full table is in the
results file):

| Target node | Comment-seeds | Ratings | Observed share | Predicted, graph | graph + text |
|---|---|---|---|---|---|
| asian people | 34 | 2,468 | 0.917 | 0.541 | 0.612 |
| chinese people | 34 | 2,431 | 0.947 | 0.641 | 0.773 |
| hispanic people | 45 | 1,308 | 0.919 | 0.781 | 0.808 |
| black people | 363 | 5,942 | 0.798 | 0.737 | 0.763 |
| jewish people | 218 | 5,888 | 0.831 | 0.800 | 0.821 |
| gay men | 175 | 596 | 0.770 | 0.693 | 0.706 |
| muslims | 342 | 4,308 | 0.661 | 0.641 | 0.631 |
| women | 711 | 3,902 | 0.487 | 0.477 | 0.445 |
| gay people | 247 | 1,641 | 0.593 | 0.611 | 0.477 |
| white people | 345 | 1,194 | 0.322 | 0.330 | 0.312 |
| christians | 147 | 1,962 | 0.078 | 0.153 | 0.097 |
| trans women | 54 | 186 | 0.194 | 0.269 | 0.260 |

Stated hostility at Asian, Chinese and Hispanic people is read at half to four fifths of its observed rate; the
rows are a few linking comments with hundreds of raters each (section 4), so the raters' number is firm and the
comments are few. Hostility at Christians, trans women and Americans is read above its rate. The large targets
(Black people, Jewish people, Muslims, women) are within three to six points.

## 4. The linking comments

All 49 linking comments held out on some seed, ranked by total excess; ten carry 85% of their excess, and 13 of 49
lose more than 0.1 nats per rating. The largest misses are stated, slur-bearing hostility toward Asian, Hispanic
and immigrant targets that nearly every one of several hundred raters calls hate and the pool reads at a coin
toss: Chinese people dehumanized as insects with a slur and blamed for theft and extinction (four stated hostile
edges; predicted 0.47, observed 0.96, 759 raters); an Asian woman told to go back with a mock-Chinese phrase (0.32
against 0.88); an ethnic slur for Mexicans with "losers" (0.43 against 0.95); a slur for Asians with a call to
deport or kill them (0.66 against 0.97, and the text residual does not help); a man insulted with an ape
comparison and his immigrant status (0.38 against 0.81). Two misses are the quoted or hashtagged kind from section
3 at scale: a quoted line about killing Black people, which the graph read only as mocking the person quoted (0.60
against 0.98), and a lynching threat under a white-power hashtag (0.58 against 0.99).

The over-predictions are informative in the other direction. A long antisemitic and anti-immigrant rant with
calls for death is predicted at 0.90 and observed at 0.71, with 77 of 781 raters answering unclear; hostility at
Christians at 0.16 against 0.04. Bare declarations of hatred without a slur or a dehumanizing figure get far less
than unanimity from the raters, and the model has learned it: "I hate Black people and minorities" 0.36 predicted
against 0.30 observed (392 raters); "gay people should die" 0.64 against 0.57 (791); a wish that the Holocaust had
happened 0.53 against 0.60 (790). The raters' hate vote wants a slur or a figure, not a declaration.

Within a divided linking comment the raters in fifths by fitted threshold are ordered monotonically in their
observed yes share (the call to expel immigrants: 0.21, 0.39, 0.51, 0.69, 0.81 across the threshold fifths, against
0.48 to 0.57 across the axis fifths), and the within-comment AUC of the votes is 0.55 to 0.79 with the fitted
offsets against 0.32 to 0.69 from the survey alone. The disagreement on one comment is placed on the threshold.

## 5. The raters

The fitted offsets (eps_z, eps_b) against the survey-only reading, on the test votes, pooled over seeds:

| Worker's training ratings | Test ratings | Raters with 3 or more test votes | Gain per vote | Share of raters the offsets hurt |
|---|---|---|---|---|
| 0 to 4 | 1,097 | 220 | -0.011 | 0.47 |
| 5 to 9 | 24,178 | 4,495 | -0.008 | 0.46 |
| 10 to 14 | 56,780 | 10,638 | -0.014 | 0.44 |
| 15 or more | 20,259 | 3,524 | -0.024 | 0.41 |

The offsets are worth 0.015 nats per vote in all (1,490 nats), more with depth, and they make 49% of the 7,738
raters with five or more test votes worse. The raters hurt most are the inconsistent ones: training yes rates of
0.00 to 0.26 and test yes rates of 0.38 to 0.60, so the threshold fitted to their training votes places them
lenient and their test votes are not (gains of +0.14 to +0.34 nats per vote). The raters helped most are the
consistently severe: training yes rates 0.57 to 0.87, test 0.64 to 0.90, thresholds at the top of the pool,
gains of -0.28 to -0.86 per vote. At a dozen ratings the rater term is a bet on consistency, and half the raters
do not pay it back.

## Reading

1. **The raters' hate vote is in part lexical, and the graph as drawn is not.** The single costliest reading in
   the corpus is a slur word in a post whose act is not hostile to the group the word names: 0.81 nats per vote,
   five times the overall rate, with the raters at 0.69 yes and the graph arm at 0.27. Opus draws the act and
   leaves the word out when the act is friendly, and its notes show it knew the word was there. The claim in
   one-graph-many-readers.md puts "the words that carry them" inside the invariant graph; this is the case where
   the graph omits a word that the judges weigh, and the fix is a graph element, not a reader parameter: a
   slur-use edge (the word, the group it names, and its use: hostile, addressed, in-group, quoted, reclaimed),
   which the pool and each reader then weigh as they weigh carriage. Some readers count every use; the readers'
   weight on that edge is what the per-rater model would then estimate. The fine-tuned text residual already
   supplies the word (it closes 24 of 28), which is a large part of its 0.011 nats over the graph.
2. **Slur-bearing hostility toward Asian and Hispanic targets is under-read by the pool.** Near-unanimous raters
   (0.92 to 0.95) and a pool reading of 0.54 to 0.78, against three to six points on the large targets. The
   comments are few and heavily rated, so the pool's weight for those nodes is learned from few comments and
   shrunk; whether a node embedding shared across targets or a weaker prior closes it is a fit, not a reading.
3. **Bare declarations of hatred are not hate speech to most raters, and the model knows it.** A declaration
   without a slur or a dehumanizing figure gets 30 to 60% yes from hundreds of raters, and the pool predicts 36 to
   64%. The under-prediction is on words and figures, not on declared intent.
4. **The split is placed on the threshold.** Within divided comments the fitted offsets order the raters at 0.69
   against 0.58 from the survey; on the linking comments the threshold fifths are monotone in the observed share
   and the axis fifths are flat. Confident calls on divided comments and divisions predicted on unanimous ones
   are 20% of the excess together; the text residual reduces them by a third, no more.
5. **The rater term is a bet on consistency that half the raters do not pay back.** It is worth more with depth
   (0.024 nats per vote at 15 or more ratings against 0.008 at 5 to 9) and still hurts 41% of the deepest raters,
   because a rater whose yes rate moves by 0.3 to 0.5 between their training and test votes is placed by the
   former. This is the per-rater noise explanations.md found between judges, seen from the rater's side.

What follows: a slur-use edge in the graph prompt and a refit of the joint model, scored on the cell above; the
same reading on Wikipedia Talk (NEXT.md "Reading the residuals", item 2), where the rater term is worth twenty
times more on attack and the deep workers' worst votes are the test of what a threshold and one axis leave out.
