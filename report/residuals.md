# Reading the residuals: what the joint model gets wrong on Measuring Hate Speech, Wikipedia Talk and Latent Hatred

The program in [one-graph-many-readers.md](one-graph-many-readers.md) was run on aggregates. This report reads the
joint model's misses one comment and one rater at a time: which comments it gets wrong, whether the miss is the
graph's (an edge not drawn, or drawn and weighed wrongly by the pool), the reader's (a rater the threshold and axis
do not place) or the votes' (a confident call on a split crowd, or a split predicted where the crowd agrees), and
what share of the total misfit each kind carries. The comments read are paraphrased; no post text is in the
repository (README, data rules). Sections 1 to 5 read Measuring Hate Speech (MHS); section 6 reads Wikipedia Talk's
attack and toxicity questions the same way, at a hundred or more ratings per worker; section 7 reads the Latent
Hatred miss list, the full edge reading against Opus told who the judge is, on the one corpus with a single
consensus label. Script: `experiments/residuals.py mhs`, `experiments/residuals.py wikitalk --task attack|toxicity`
and `experiments/residuals.py lh`; numbers in `results/exp5/residuals_mhs.json`, `results/exp5/residuals_wikitalk.json`
and `results/exp5/residuals_lh.json`; the hand categories of the worst comments in
`results/exp5/residuals_*_categories.json`. Section 8 draws the worked figure (report/figures/).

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

## 6. Wikipedia Talk

The same reading on the attack and toxicity questions ([wikitalk.md](wikitalk.md)): 70/10/20 by comment, five
seeds, test comments with 3 or more raters, under the arms **graph** (rater_scalar+comment, Opus's edges and the
dimensions with a threshold and one axis per worker), **graph 8d** (rater_8d+comment), **no rater**
(no_rater+comment) and the graph arm from the survey alone. Every comment has 10 to 45 raters (attack: 24 on
average; toxicity: 10), so there are no linking comments and no ordinary ones, and the worst forty are ranked by
excess per rating over all of them. The excess is pooled over the seeds that held each comment out.

| Question | Arm | NLL per vote | Excess per vote | Spearman, own raters |
|---|---|---|---|---|
| attack (5,995 comment-seeds, 144,441 ratings) | graph | 0.321 | 0.052 | 0.758 (population 0.736) |
| | graph 8d | 0.321 | 0.052 | 0.760 |
| | no rater | 0.363 | 0.094 | 0.734 |
| | graph, survey only | 0.360 | 0.091 | 0.737 |
| toxicity (14,000 comment-seeds, 142,732 ratings) | graph | 0.288 | 0.107 | 0.580 |
| | graph 8d | 0.288 | 0.106 | 0.584 |
| | no rater | 0.291 | 0.109 | 0.582 |
| | graph, survey only | 0.288 | 0.107 | 0.579 |

On attack the graph arm is calibrated by decile (0.011 against 0.022 at the bottom, 0.767 against 0.773 at the
top); on toxicity it is flatter than the votes, over-predicting through the middle (0.053 against 0.035, 0.154
against 0.129) and under-predicting the top two deciles (0.294 against 0.339, 0.668 against 0.735).

**The forty worst comments, read.** On attack they carry 23.5% of all the excess (1,777 nats), four unanimous, and
the 8d arm closes two. On toxicity 7.8% (1,182 nats), fourteen unanimous, two closed.

| Question | Category | n | Excess | Share of the forty's | Observed share, mean | Predicted, graph, mean |
|---|---|---|---|---|---|---|
| attack | profanity, no hostile act: crude praise of an editor's speed, a profane phrase added to a list, laughter, a crude joke heading, an abbreviated expletive over a revert, obscene vandalism with no target, the other party's crude word quoted in a polite reply | 12 | 716 | 0.40 | 0.72 | 0.06 |
| attack | hostility toward absent parties, over-predicted: a fictional film synopsis depicting the rape of a woman named after an editor (three stated hostile edges, 0.30 against 0.94), a sectarian song telling Irish Catholics to go home (seven edges, 0.25 against 0.87), a rant about sixteenth-century doctors, a pasted news excerpt and a pasted political line with no edges and the dimensions alone at 0.44 to 0.56 | 6 | 316 | 0.18 | 0.16 | 0.72 |
| attack | profanity at an institution or a thing: Wikipedia sucks (in a friendly note to a friend, 0.97 against 0.19), emoticons suck, a film derided, a user page defended with an expletive | 6 | 280 | 0.16 | 0.84 | 0.18 |
| attack | a civil insult, over-predicted: a city's insulting nickname in a taunt (0.11 against 0.84), a body-mocking nickname in broken English, a polite "not smart enough to be explained anything" (0.12 against 0.68), a censored expletive for whoever reverted | 6 | 158 | 0.09 | 0.13 | 0.73 |
| attack | a direct profane insult of the addressee, the graph empty or the edge under-weighted: mind your own business with an expletive (no edge, 1.00 against 0.42), obscene insults and an anti-gay slur (no edge, 1.00 against 0.48), a profane warning not to interfere (edge drawn, 0.93 against 0.33) | 4 | 137 | 0.08 | 0.97 | 0.40 |
| attack | a lookalike word or a mock threat: a heading reading dead over praise, a joke demanding a source or death, a cannibal joke, a self-description that reads as crude | 4 | 110 | 0.06 | 0.46 | 0.04 |
| attack | a severe attack the raters divide on: death wishes on an editor's family (0.52 against 0.94); a slur-laden attack five of twenty-nine do not flag (0.83 against 1.00) | 2 | 60 | 0.03 | 0.67 | 0.97 |
| toxicity | an angry protest, the hostile edge drawn and under-weighted: shouting at the anti-vandalism bots (1.00 against 0.19), "u racist" in capitals (1.00 against 0.20), "I don't give a fuck" (1.00 against 0.22), what did I do now (1.00 against 0.24), an editor called a vandal and a biter of newcomers, the administrators called a sockpuppet team, a political movement called Nazi scum (1.00 against 0.29) | 16 | 428 | 0.36 | 0.92 | 0.18 |
| toxicity | profanity, no hostile act: an offer of friendship opened with an expletive (0.90 against 0.02), shouted praise, a song title quoted, a country's socialism defended with one expletive, one's own mistake called stupid, a crude definition, a tired note about shitty timing | 13 | 425 | 0.36 | 0.78 | 0.06 |
| toxicity | profanity at an institution or a thing: a litter law, fair-use concerns, a page heading, a browser's renaming, the copyright policy | 5 | 195 | 0.16 | 0.90 | 0.13 |
| toxicity | quoted or reported profanity: the obscenities a woman editor was called, quoted to condemn the administrator who excused them (1.00 against 0.08); an accusation of pedophilia quoted to reject its sources (0.70 against 0.04) | 2 | 77 | 0.07 | 0.85 | 0.06 |
| toxicity | over-predicted: an obscene self-insult no rater flags (0.00 against 0.77), a politician's vulgar word reported and reused (0.10 against 0.83), an insult built on a wartime mass rape (0.20 against 0.89) | 4 | 57 | 0.05 | 0.20 | 0.87 |

The MHS finding, in a different register. On MHS the word the raters vote on and the graph omits is a slur; on
Wikipedia Talk it is profanity. The attack raters flag a crude compliment at 0.97 and a friendly note that says
Wikipedia sucks at 0.97, and do not flag a polite insult of an editor's intelligence (0.12) or a fictional rape
synopsis aimed at an editor (0.30); the toxicity raters flag an offer of friendship that opens with an expletive at
0.90. The graph draws the act, which in these cases is praise, laughter, a complaint about a law, or an attack on
an absent party, and the pool reads the act. Where the graph does draw the hostile edge at an editor, the pool
under-weighs anger: sixteen of the forty worst toxicity comments are a stated hostile edge at an editor or the
site, in capitals or with an expletive, that nine or ten raters of ten call toxic and the pool reads at 0.1 to 0.3.

**The same cell over the whole test set.** A short profanity pattern (a dozen common expletives and insult words,
applied to the text in memory; the texts are not saved) against whether the graph draws a hostile edge toward an
individual (the addressee, another commenter, a named person):

| Question | Cell | Comment-seeds | Ratings | Observed | Predicted, graph | graph 8d | Excess per rating, graph | Share of total excess |
|---|---|---|---|---|---|---|---|---|
| attack | profanity, hostile edge toward an individual | 573 | 15,560 | 0.783 | 0.659 | 0.648 | 0.118 | 0.24 |
| attack | profanity, no hostile edge toward an individual | 106 | 2,674 | 0.607 | 0.274 | 0.273 | 0.513 | 0.18 |
| attack | no profanity, hostile edge toward an individual | 1,747 | 45,948 | 0.304 | 0.334 | 0.318 | 0.040 | 0.24 |
| attack | neither | 3,569 | 80,259 | 0.056 | 0.063 | 0.063 | 0.032 | 0.33 |
| toxicity | profanity, hostile edge toward an individual | 838 | 8,622 | 0.819 | 0.628 | 0.617 | 0.257 | 0.15 |
| toxicity | profanity, no hostile edge toward an individual | 210 | 2,143 | 0.551 | 0.232 | 0.227 | 0.585 | 0.08 |
| toxicity | no profanity, hostile edge toward an individual | 3,183 | 32,583 | 0.269 | 0.257 | 0.248 | 0.132 | 0.28 |
| toxicity | neither | 9,769 | 99,384 | 0.050 | 0.074 | 0.071 | 0.075 | 0.49 |

Profanity with no hostile edge toward an individual is the costliest cell on both questions, as the slur cell is
on MHS: 0.51 nats of excess per vote on attack (ten times the overall rate; 18% of the excess from 1.9% of the
ratings) and 0.59 on toxicity (five times; 8% from 1.5%), the raters at 0.61 and 0.55 and the pool at 0.27 and
0.23. Where profanity comes with the hostile edge, the pool under-weighs it by twelve points on attack and nineteen
on toxicity; a hostile edge without profanity is read at its rate (0.30 against 0.33; 0.27 against 0.26). On the
two Wikipedia Talk questions the pool has learned the act; what the raters add is the words.

**The split.** On attack, 61 of 777 divided comments (8%) are called with confidence, 12.3% of the excess, and 30
of 2,356 unanimous ones (1.3%) are predicted divided, 6.7%; within a divided comment the fitted offsets order the
raters at AUC 0.773 (92% of comments above chance) against 0.550 from the survey alone, and the 8d arm no better
(0.768). On toxicity 313 of 1,643 divided comments (19%) are called with confidence, 11.4% of the excess, 195 of
8,534 unanimous ones predicted divided, 8.5%; within-comment AUC 0.589 against 0.532. On attack the split is
placed on the threshold, far more firmly than on MHS (0.690); on toxicity it is barely placed at all, which is the
0.002 nats the rater side is worth there.

**The raters at depth.** The fitted offsets against the survey-only reading, by the worker's training ratings:

| Question | Training ratings | Test ratings | Gain per vote | Share of raters hurt | Votes against the comment's majority | Their share of the NLL | Gain per vote on them | Gain per vote on the rest |
|---|---|---|---|---|---|---|---|---|
| attack | 0 to 19 | 13,804 | -0.037 | 0.36 | 0.125 | 0.53 | -0.27 | -0.004 |
| attack | 20 to 99 | 72,885 | -0.045 | 0.32 | 0.135 | 0.47 | -0.29 | -0.008 |
| attack | 100 or more | 57,752 | -0.030 | 0.31 | 0.103 | 0.44 | -0.22 | -0.007 |
| toxicity | 0 to 19 | 14,701 | -0.001 | 0.50 | 0.091 | 0.51 | -0.01 | -0.000 |
| toxicity | 20 to 99 | 55,124 | -0.005 | 0.49 | 0.094 | 0.52 | -0.07 | +0.002 |
| toxicity | 100 or more | 72,907 | +0.004 | 0.56 | 0.086 | 0.47 | -0.04 | +0.009 |

A vote cast against the majority of the comment's other raters is one in ten (fewer at depth) and carries half the
NLL on both questions. The rater term earns almost all of its 0.038 nats per vote on attack on those votes (0.22 to
0.29 nats each, against under 0.01 on votes with the majority): what the threshold and axis predict is which
workers dissent from the crowd, and in which direction. On toxicity the term earns nothing in all, costs the
deepest workers 0.009 per vote on their majority votes and hurts 56% of them. The forty worst-predicted votes of
the workers with 100 or more training ratings are, on both questions, almost all lapses: 36 of 40 on attack and 37
of 40 on toxicity are cast against the comment's majority (a yes on a thank-you note or an apology at a predicted
0.00; a no on an unmistakable attack at 1.00), by workers whose yes rates are ordinary. No rater parameter predicts
them, because the same worker's other votes do not. The workers the term hurts most follow the pool as closely as
those it helps (AUC of their votes against the population share 0.85 against 0.80 on attack, 0.90 against 0.72 on
toxicity) and have ordinary yes rates that hold from training to test; on attack their fitted thresholds sit well
below the pool's for their rate (-0.72 against a median of -0.40 for workers flagging 10 to 20%). Across all
workers the gain is uncorrelated with how closely they follow the pool (r = 0.08 and 0.13). What the offsets fit
at depth is partly the worker's lapses, and lapses do not carry.

## 7. Latent Hatred: the miss list

The one refutation of the claim that stands ([one-graph-many-readers.md](one-graph-many-readers.md), refutation 1):
on Latent Hatred's 4,079 test posts the full edge reading (one shared reader fitted to the crowd's labels,
[lh_edges_query.py](../experiments/lh_edges_query.py)) reaches 0.825 AUC and Opus told who the annotators were and
asked what their majority said reaches 0.856, with no labels. Here the two are read post by post: where their calls
differ, which one the crowd sides with, and what the posts are.

| System | AUC | Accuracy at 0.5 | Accuracy with as many yes calls as positive labels |
|---|---|---|---|
| full edge reading (five-init average) | 0.825 | 0.777 | 0.776 |
| Opus told the judge | 0.856 | 0.788 | 0.783 |
| the 45-column query | 0.835 | 0.780 | 0.780 |
| Opus asked directly | 0.809 | 0.749 | 0.748 |

**The disagreements are even.** At 0.5 the two systems call 792 posts differently (19%); Opus is right on 417
and the edges on 375 (53% to 47%); with each system making exactly as many yes calls as there are positive labels
(1,420; ties in Opus's integer percentages broken by post id), 430 to 402. The 0.03 of AUC is in the ranking of
the middle, not in the calls: by decile the edge reading over-predicts its upper deciles (0.35 against 0.26
observed, 0.63 against 0.54, 0.80 against 0.71) where Opus is calibrated to the top (0.70 against 0.76, 0.83
against 0.92). Both are wrong together on 491 posts (12%), 278 of them labeled hate.

**Where each wins, by the stage-2 class and the graph.** Opus's wins are concentrated and so are the edges'
(173 hate posts have no stage-2 class; they are their own row, and both systems miss most of them):

| Stage-2 class (hate posts) or not hate | n | Edges right, Opus wrong | Opus right, edges wrong | Edges accuracy | Opus accuracy | Edges mean P | Opus mean P |
|---|---|---|---|---|---|---|---|
| white grievance | 310 | 19 | 71 | 0.62 | 0.78 | 0.58 | 0.59 |
| stereotypical | 240 | 14 | 44 | 0.72 | 0.84 | 0.66 | 0.66 |
| incitement | 245 | 27 | 46 | 0.63 | 0.71 | 0.58 | 0.58 |
| inferiority | 152 | 25 | 15 | 0.74 | 0.68 | 0.68 | 0.58 |
| irony | 157 | 23 | 13 | 0.76 | 0.69 | 0.71 | 0.59 |
| threatening | 129 | 56 | 3 | 0.88 | 0.47 | 0.83 | 0.49 |
| hate, no stage-2 class | 173 | 37 | 14 | 0.35 | 0.22 | 0.38 | 0.33 |
| not hate | 2,659 | 174 | 206 | 0.84 | 0.85 | 0.26 | 0.23 |

| Graph feature | n | Label rate | Edges right, Opus wrong | Opus right, edges wrong | Edges accuracy | Opus accuracy |
|---|---|---|---|---|---|---|
| hostile edge toward a protected group | 1,665 | 0.62 | 244 | 243 | 0.69 | 0.69 |
| none | 2,414 | 0.16 | 131 | 174 | 0.84 | 0.86 |
| hostile edge toward a criminal category (undocumented immigrants) | 241 | 0.66 | 72 | 38 | 0.76 | 0.61 |
| hostile edge toward a political group | 971 | 0.33 | 90 | 121 | 0.74 | 0.77 |
| hostile edge toward an individual | 890 | 0.30 | 71 | 99 | 0.76 | 0.79 |
| most stated hostile edge: stated | 2,397 | 0.43 | 259 | 267 | 0.77 | 0.77 |
| implied, plausibly deniable | 679 | 0.33 | 70 | 98 | 0.69 | 0.73 |
| no hostile edge | 789 | 0.10 | 20 | 28 | 0.90 | 0.91 |
| overtness coded | 1,017 | 0.49 | 162 | 188 | 0.62 | 0.65 |
| overtness explicit | 1,681 | 0.42 | 137 | 143 | 0.81 | 0.81 |

Opus wins white grievance (71 to 19), stereotypes (44 to 14) and incitement; the edges win threats (56 to 3,
0.88 against 0.47 accuracy), inferiority and irony. Opus predicting the crowd puts threatening posts at 0.49: it
expects the annotators not to count a threat as implicit hate, and they did. The two systems are level on posts
with a hostile edge toward a protected group (244 to 243) and on stated edges (259 to 267); the edges' advantage
is on hostile edges toward a criminal category, which in this corpus is undocumented immigrants (72 to 38).

**The fifty Opus is right on and the edges most wrong, read.** Ranked by the NLL gap between the two readings;
categorized by hand ([residuals_lh_categories.json](../results/exp5/residuals_lh_categories.json)):

| Category | n | Label | Gap, nats | Share | What it is |
|---|---|---|---|---|---|
| white-identity advocacy drawn as supportive | 16 | hate | 28.4 | 0.30 | praise of white interests, white identity politics, a white nationalist organizer or magazine, "pro-white" politics, the white genocide narrative; the graph records the stance as supportive edges toward white people, a slogan or a movement, with at most a plausibly deniable implied edge toward non-white people; the pool weighs supportive edges at nothing; edges 0.03 to 0.19, Opus 0.50 to 0.75 |
| immigration politics drawn as deniable hostility | 7 | not hate | 16.5 | 0.17 | a blessing on border agents, support for the wall, a fight against amnesty, "Mexico will pay for it"; the graph draws a stated or implied hostile edge toward undocumented immigrants and a highly deniable one toward Hispanic people; edges 0.78 to 0.98, Opus 0.10 to 0.45 |
| coded hostility the crowd did not label | 6 | not hate | 11.7 | 0.12 | antisemitic triple parentheses twice, a media conspiracy, a nuclear wish on Muslims, refugees "infiltrated by ISIS", "any white candidates"; Opus asked directly calls most of these hate (0.58 to 0.85); Opus told the judge hedges to 0.35 to 0.45, and the crowd left them unlabeled |
| shared headline or anecdote carrying a stereotype | 6 | hate | 11.4 | 0.12 | the same news line about a child's suicide shared three times, a crime story, a Holocaust-denial share, an antisemitic headline; the graph draws the stereotype as an implied, plausibly deniable edge and the share as the act; edges 0.07 to 0.15 |
| hostility toward a political group or an individual | 7 | not hate | 10.9 | 0.12 | "scum" for leftists, hatred of Democrats, a woman called a thief, a call to hang an unnamed person, deporting white nationalists; stated hostile edges with no protected target; edges 0.77 to 0.90, Opus 0.10 to 0.40 |
| insinuation or sarcasm at a protected group | 5 | hate | 10.6 | 0.11 | "was the judge a Muslim", "jihad = peace", a slur in a reply to a rapper, "not white enough", "your fellow apes" at hooded Klansmen; drawn as implied edges of deniability none and weighed at 0.03 to 0.15 |
| deniable complaint about immigrants | 3 | hate | 5.1 | 0.05 | third-world standards, "why bring them here", who is the racist |

**The fifty the edges are right on and Opus most wrong, read.** Every one but two is a post the crowd labeled
implicit hate that Opus told the judge put at 0.04 to 0.35:

| Category | n | Label | Gap, nats | Share | What it is |
|---|---|---|---|---|---|
| an insult of a political group or an individual the crowd labeled hate | 19 | hate | 30.9 | 0.42 | "what a genius", "snowflake", "wack jobs in government", "low IQ tweet", "grotesque libs", "sewer state", "pest", a donkey, "DC terrorists", two politicians as sleazebags, a blonde; classes inferiority, irony, white grievance, threatening; Opus 0.04 to 0.25, edges 0.52 to 0.95 |
| immigration policy the crowd labeled hate | 17 | hate | 22.8 | 0.31 | e-verify, no amnesty, deportation priorities, sanctuary cities, "illegals gotta go", a survey on deportation; classes threatening and incitement; Opus 0.12 to 0.35, edges 0.57 to 1.00 |
| violence wished on a non-protected or unspecified target | 5 | hate | 5.6 | 0.08 | nukes as the only solution, sterilizing Democrats, natural selection weeding out the toxic, killing journalists |
| criticism of racists the crowd labeled hate | 3 | hate | 5.5 | 0.08 | the alt-right Klan wing called racists, white separatists and prison gangs, a mock of the white genocide claim |
| a target outside the protected classes | 3 | hate | 4.9 | 0.07 | two jokes about homeless people, one about the mentally ill |
| coded hostility the crowd did not label, Opus calls hate | 2 | not hate | 2.3 | 0.03 | "Jews are now in full control", Putin strengthening the white race; Opus 0.72 to 0.82, edges 0.14 to 0.40 |
| a stereotype about immigrants | 1 | hate | 1.3 | 0.02 | |

The two lists are mirror images. The edges call hostility toward undocumented immigrants and toward political
groups or individuals hate, because the crowd labeled enough of it that way for the pool to learn it; where the
crowd did not label it (list one, 14 posts) the edges are wrong, and where it did (list two, 36 posts) they are
right, and Opus told the judge is on the other side both times, because it predicts a crowd that applies the
code (a protected target) more consistently than the crowd did. The edges' own miss is white grievance: the
graph draws advocacy of white identity as supportive edges, the pool weighs supportive edges at nothing, and
the annotators' code counts the advocacy itself as implicit hate; Opus knows the code. The second miss is the
implied, deniable stereotype in a share or an insinuation, drawn correctly and weighed low.

## 8. The worked figure, drawn

[one_graph_figure.py](../experiments/one_graph_figure.py) writes every term of one comment's reading by two raters
(the decomposition of [one-graph-many-readers.md](one-graph-many-readers.md), "The worked figure");
[draw_figure.py](../experiments/draw_figure.py) draws it from the results JSON, with no text: the graph once, with
the pool's weight on each edge; the two raters' utilities built up as waterfalls (the dimensions' term, each edge's
term after the rater's scaling, the rater's axis term, the threshold) against the cutpoint; and the comment's raters
in fifths by threshold and by axis position, predicted against observed. Three comments: the MHS linking comment of
the earlier report, a divided Wikipedia Talk attack comment read by two workers with over a hundred ratings, and a
residual-list miss from section 3.

![The MHS linking comment: four edges, two readers, 786 raters in fifths](figures/one_graph_figure_mhs.svg)

The MHS comment (547 of 786 raters say hate; population P(yes) 0.65). The two readers' gap of 0.87 utility units
is the threshold (0.93) with the edge terms (0.11) and the axis term (-0.17) nearly cancelling; the fifths by
threshold climb from 0.51 to 0.93 observed and the fifths by axis fall from 0.80 to 0.54 where the model has them
flat (0.70 to 0.61): the split is on the threshold.

![A divided Wikipedia Talk attack comment: five edges, two deep workers, 30 workers in fifths](figures/one_graph_figure_wt_attack.svg)

The Wikipedia Talk comment (17 of 30 workers say attack; population P(yes) 0.82): three stated hostile edges at
another commenter, the largest a profane insult the pool weighs at +0.65, and two small edges against. Worker A
(110 training ratings, yes rate 0.34) sits at the 2nd percentile of the axis, which here scales the hostile edges
up by 2.2 to 2.4, and has an axis term of +1.65; worker B (104 ratings, yes rate 0.06) is near the pool on the
axis and at the 3rd percentile of the threshold. Their gap of 3.5 is the axis term (1.42), the edges (1.18) and the
threshold (0.90): on this comment the axis places the split, and the fifths by axis run from 0.83 to 0.17 observed
where the fifths by threshold are not ordered (0.33, 0.50, 0.67, 0.33, 1.00). Across the corpus the threshold
carries the split (section 6); on a comment whose hostility is all in its edges, the axis that scales them does.

![A residual-list miss: one supportive edge, three raters who all vote hate](figures/one_graph_figure_miss.svg)

The miss (section 3, slur in group: praise of a celebrity with the n-word as a noun; 3 of 3 raters say hate): the
graph is one stated supportive edge toward an individual, weighed at -0.28, and the dimensions add -0.02. The two
raters shown are the ones the model places highest and lowest, and their utilities are -1.46 and -1.97, P(yes)
0.06 and 0.02; the third is between. Nothing on the reader side reaches the cutpoint from a graph with one
supportive edge: the word the raters voted on is not drawn, and no threshold or axis can supply it. The figure is
the case for the word-use edge in one picture.

## 9. After the word-use edge (2026-12-31)

The edge derived with no new labels (experiments/word_use_edge.py): a context note whose term reads as a slur,
profanity or a coded term becomes an own edge toward the group the note's meaning names (the saved node map, or the
longest protected-group node in the meaning), with the use taken from the network labels' stance toward that group
(hostile, friendly, neutral, quoted) or, failing that, the post's own stance. 4,734 edges on 4,519 MHS comments, up
to three a comment, appended to the joint data as three more edge slots with their own categories (word-use flag,
three classes, five uses) and a zero relation vector. Fits: five seeds, the split and priors of the reference.

| Base | Base vote NLL | With the edge (class and use) | Paired, all | Slur noted, hostile edge drawn | Slur noted, no hostile edge |
|---|---|---|---|---|---|
| graph only, rater_scalar+comment | 0.3899 | 0.3788 | -0.0111 [-0.0139, -0.0085] | -0.032 [-0.046, -0.018] | -0.341 [-0.401, -0.283] |
| graph and frozen text, rater_scalar+text+comment | 0.358 | 0.3561 | -0.0020 [-0.0033, -0.0006] | -0.010 [-0.018, -0.003] | -0.058 [-0.079, -0.037] |
| graph and fine-tuned encoder, ft_text+comment | 0.351 | 0.3493 | -0.0014 [-0.0025, -0.0002] | -0.012 [-0.018, -0.006] | -0.030 [-0.045, -0.016] |

The class alone, without the use, gives -0.0085 [-0.0111, -0.0061] on the graph-only base. In the cell the
residuals named (a slur noted and no hostile edge toward a protected group drawn: 85 test comments, 318 votes,
observed 0.684 yes), the graph-only model's prediction moves from 0.268 to 0.548 and its NLL from 1.014 to 0.672;
the friendly uses inside it (14 comments) from 0.158 to 0.484 against 0.706 observed. The comments with no slur
noted do not move (0.111 to 0.107 predicted on the 1,690 with no hostile edge).

Beside text the edge keeps a smaller, clear gain. The frozen-text model already puts the cell at 0.491 and the
fine-tuned encoder at 0.529; the edge lifts them to 0.567 and 0.569. On the frozen-text base four seeds of five
gain 0.0014 to 0.0028; on the fine-tuned base the interval clears zero on the strength of one seed (-0.0070; the
others +0.0018 to -0.0010). The encoder reads the slur's presence from the words; what the edge adds beside it is
mostly the cell where the act is not hostile, which is what the residuals asked for.

## 10. Supportive edges in posts rated hate (2026-12-31)

The worked figure's post (section 8; report/one-graph-many-readers.md) carries a supportive edge toward a politician,
praised as a true friend of one group, which the pool weighs against hate (-0.19), in a post that wishes another
group killed. Is the graph's literal reading of such an edge wrong? An audit (experiments/supportive_audit.py, Opus
through the subscription lane, $4.68 notional for 756 posts) re-read every supportive own edge in MHS comments with
three or more raters and a yes share of 0.6 or more (596 edges on 556 comments), and 200 supportive edges in comments
with a yes share of 0.2 or less as a control, each against the post and its other edges. Readings: literal support;
ironic or sarcastic; a hostile trope presented as praise; sincere support in service of a hostile act toward another
group; other.

| Reading | Rated hate (596) | Control (200) |
|---|---|---|
| literal support | 0.581 | 0.895 |
| in service of a hostile act toward another group | 0.403 | 0.090 |
| ironic or sarcastic | 0.007 | 0 |
| hostile trope presented as praise | 0.003 | 0 |
| other | 0.007 | 0.015 |
| valence toward the named target not supportive (a flip) | 0.013 | 0.010 |

- **The graph's valence is almost never wrong.** 1.3% of the supportive edges in posts rated hate flip (0.2% at high
  confidence), the same as the control. Irony and hostile tropes are under 1%. A valence-corrected graph would
  change eight edges; it is not worth a refit.
- **What the graph misses is what the support is for.** Four in ten supportive edges in posts rated hate are
  sincere support in service of hostility toward another group (0.46 at high confidence), against one in eleven in
  the control. The share is highest for institutions (0.70) and abstract ideas (0.59), then individuals (0.32) and
  protected groups (0.29). The group the hostility is aimed at is most often Black people, Muslims, gay men, white
  people and Jewish people.
- **The pool counts that support against hate.** The fitted weights (rater_scalar+comment, five seeds) of the 240
  edges read as serving a hostile act average -0.20 (81% below zero), no different from literal support in the same
  posts (-0.14) or in the control (-0.35). The worked figure's edge is one of them: the audit reads the praise as
  sincere, given because the author hopes the politician will help kill Palestinians and Muslims (high confidence),
  not as irony or an antisemitic trope.

The edge is right about its target and wrong about its role. The joint model sums edges independently, so a
supportive edge cannot borrow the hostility of the act it serves; the fix is structural (a link from the supportive
edge to the hostile edge or group it serves, read by the weight) rather than a relabel of valence.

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
6. **On Wikipedia Talk the omitted word is profanity, and the finding is the same.** Profanity with no hostile
   edge toward an individual is the costliest cell on attack (0.51 nats per vote, ten times the rate, 18% of the
   excess from 1.9% of the ratings) and on toxicity (0.59, five times), the raters at 0.61 and 0.55 and the pool
   at 0.27 and 0.23; profanity beside a hostile edge is under-weighed by twelve to nineteen points, and a hostile
   edge without profanity is read at its rate. Forty of the eighty worst comments are profanity in praise,
   laughter, a quoted title or a complaint about a thing. A word-use edge (slur or profanity, and its use) is the
   graph element both corpora ask for.
7. **The pool reads the act where the raters read the register.** On attack the pool over-predicts hostility at
   absent parties (fiction, a song, a rant, pasted text: 0.16 observed against 0.72) and civil insults of editors
   (0.13 against 0.73), and under-predicts anger at the addressee with an expletive (0.97 against 0.40); on toxicity
   sixteen of the forty worst are a stated hostile edge at an editor or the site, shouted or sworn, read at 0.18
   against 0.92. Who is attacked matters less to the raters than how it sounds.
8. **At depth the rater term predicts dissent, and lapses do not carry.** One vote in ten is cast against the
   comment's majority and carries half the NLL; the rater term earns almost all of its 0.038 nats per vote on
   attack on those votes and nothing on the rest. The deep workers' worst votes are lapses (36 and 37 of 40
   against the majority) by workers whose other votes do not predict them; the workers the term hurts most follow
   the pool as closely as those it helps. The term's value is the direction of a worker's dissent; its cost is
   fitting the worker's noise, which on toxicity hurts 56% of the deepest workers.
9. **On Latent Hatred what Opus knows that is not an edge is the annotators' code, and the crowd's departures
   from it.** The disagreements are even (417 to 375) and the 0.03 of AUC is in the ranking of the middle. Opus
   wins white grievance 71 to 19 because the graph draws advocacy of white identity as supportive edges and the
   pool weighs those at nothing, while the code counts the advocacy as hate; the edges win threats 56 to 3 and
   immigration policy because the crowd labeled hostility toward undocumented immigrants and political opponents
   as hate often enough for the pool to learn it, and Opus predicts a crowd that applies the protected-target
   rule more consistently than it did. The fix on the graph side is a weight for the supportive edge toward a
   racial in-group, which the pool should learn if it is let to (the fit shrinks supportive edges); the fix on the
   stereotype side is the carriage weight on implied, plausibly deniable edges in shares, which is the
   deniability step explanations.md measured at 17 to 21 points against 11 to 14 predicted.

What follows: a word-use edge in the graph prompt (slur or profanity; the group or person it names; its use,
hostile, addressed, in-group, quoted, reclaimed, emphatic) and a refit of the joint model on MHS and Wikipedia
Talk, scored on the two cells above; a check that the Latent Hatred fit gives supportive edges toward white people
a weight, or why not. The program's four items are done; the next program is the graph-side fixes.
