# Reports: findings in detail

The front page is [../README.md](../README.md). This index lists every report, what it answers and where it
stands, then carries the detailed findings as they accumulated. The index is also the working outline of the
publication: the sections marked *core* are the paper, the rest are its appendices or follow-ups.

| Report | Question | Status |
|---|---|---|
| [labeling-design.md](labeling-design.md) | Why the label is a graph of typed edges and every verdict a query over it | *core*, stable since the Dec 17 pilots |
| [final-assessment.md](final-assessment.md) | The graph known: our models against Opus asked directly, Opus predicting the crowd, and the published scores on both corpora | *core*, complete 2026-12-24 |
| [graph-vs-text.md](graph-vs-text.md) | The graph against fine-tuned text models on Latent Hatred, and on the literature's 80/10/10 protocol | *core*, complete |
| [edge-weights.md](edge-weights.md) | Can a strength per edge or per feature be learned from the text, and does it help beside the graph and the text model? (Four ways; no.) | complete 2026-12-24 |
| [small-graph-model.md](small-graph-model.md) | Can the LLM's graph be distilled onto a small model that runs on a CPU: node inventory, context-note lexicon, node heads, soft targets, router, dqp audit? (At the LLM's floor on the edges, not on the dimensions; the lexicon carries the coded-name reading.) | complete 2026-12-25 |
| [joint-rater-edges.md](joint-rater-edges.md) | Can edge weights be learned from the judges, jointly with a rater embedding that masks or amplifies edges, and integrated over the population of judges? (Yes: best vote model; one rater axis; weights are judge-specific.) | complete 2026-12-25 |
| [joint-d3code.md](joint-d3code.md) | Does the joint rater-edge model hold on a second corpus, another question and another population of judges (D3CODE, offensiveness, 21 countries)? (The model holds; the edges add nothing for offensiveness; region places raters and reweights verdicts.) | complete 2026-12-25 |
| [one-graph-many-readers.md](one-graph-many-readers.md) | The claim the joint model makes, stated so it can fail: the graph is the text's and the same for every judge; the edge weights, an axis position, a threshold and the question are the judge's. Its predictions, five refutations, a worked figure (one comment, 786 raters), and every number for and against. | *core*, 2026-12-29; refutations 1, 3, 4, 5 and 2-in-small tested 2026-12-30 (the three reports below) |
| [explanations.md](explanations.md) | Is the per-edge explanation of a vote difference true of the raters, or an identity of the model? Bootstrap intervals on every term; 4,234 pairs of held-out comments differing by one edge; an interventional design costed. (Holds between comments: calibrated attribution, deniability steps as predicted; not between raters at 17 ratings each: the judge is a threshold.) | complete 2026-12-30 |
| [finetune-residual.md](finetune-residual.md) | Do Opus's edges add anything beside a backbone fine-tuned on the same votes, put in as the joint model's residual? (Yes: 0.351 against 0.362, 0.011 on every seed; the best vote model.) | complete 2026-12-30 |
| [group-axis.md](group-axis.md) | Does a rater term per target group close D3CODE's regional miss on comments about Muslims? (A per-rater term is not identifiable at 24 ratings; read from demographics it recovers a third to two fifths of the miss, additive not multiplicative, at no likelihood gain.) | D3CODE complete 2026-12-30; on Wikipedia Talk the term is shrunk to nothing too (wikitalk.md s5) |
| [wikitalk.md](wikitalk.md) | With hundreds of ratings per worker (Wikipedia Talk toxicity, attack, aggression), is a judge more than a threshold and one axis, and does a worker's transformation carry across questions? (K = 2, 4, 8 within 0.002 nats of K = 1; the deepest workers gain least; attack-fitted raters read aggression better than aggression-fitted ones and the reverse carries a fifth, thresholds correlate 0.4 and axes 0.6; the worker ids do not link toxicity to attack.) | complete 2026-12-30 |
| [residuals.md](residuals.md) | What does the joint model get wrong on MHS, Wikipedia Talk and Latent Hatred, comment by comment and rater by rater, and what share of the misfit does each kind carry? (A slur in a post whose act is friendly on MHS: raters 0.69 yes, graph 0.27, five times the excess rate, 7.8% of the misfit from 1.5% of the ratings, found from Opus's own notes; profanity with no hostile edge toward an individual on Wikipedia Talk: 0.61 against 0.27 on attack, ten times the rate; the pool reads the act, the raters the register; the split placed on the threshold on MHS and attack, not on toxicity; at depth the rater term predicts dissent and fits lapses, which do not carry; on Latent Hatred the edges and Opus told the judge disagree evenly, Opus winning white grievance 71 to 19 because the graph draws white-identity advocacy as supportive edges the pool weighs at nothing, the edges winning threats 56 to 3; the worked figure drawn for three comments under figures/.) | complete 2026-12-30 |
| [word-graph.md](word-graph.md) | Can a model build the graph from the words, read by each rater through a query, and does training it against Opus's graph help when it sees only words at test time? (Yes: 0.361 nats per MHS vote word-only, 0.013 below the text residual; under a dependency tree 0.359, level with reading Opus's graph, though the trees are not syntax; the MHS network labels done for the next round.) | 2026-12-28 (in progress) |
| [amplehate.md](amplehate.md) | Does AmpleHate's released code give its published 81.9, and does its target attention carry it? (It gives 82.2 weighted F1 and 78.5 macro-F1; BERT's [CLS] alone scores 78.7.) | 2026-12-28 (large tagger; base running) |
| [relation-embeddings.md](relation-embeddings.md) | How much of the graph do the models read, and does a learned, modeled embedding of the relations use more of it? (The 45 columns drop 0.016 of graph-only AUC, a third of a point beside the text model; the relation phrase carries the MHS edge weight; canonical relations and a relation x target term add nothing to a learned encoder.) | 2026-12-27 (experiment 4 not run) |
| [prior-art.md](prior-art.md) | Where the joint model sits in the literature: what it concedes (the item-level reader is Matchbox, the random-weights LLTM and Gerrish-Blei; b_j is many-facet Rasch severity), what it claims (a label-free relational graph as the item's only route, pooled per-edge weights, reuse across pools and questions), the nearest works (Oesterling et al. FAccT 2026; Maurer et al. 2026), with 134 fetched references in references.bib | reference, 2026-12-30; section 7 fits the prior forms as arms (gating, Oesterling, Maurer, CF); forward citations and psychometrics open |
| [architecture-review.md](architecture-review.md) | A review packet: every pipeline (labeling, the joint model, the encoder-side heads, the word-to-graph parser and its CYK chart arm, the probes and the attention ceiling) traced stage by stage with code locations, what is learned from what signal, the decisions the review is to make and the inconsistencies found | packet, 2026-12-30 |
| [worked-examples.md](worked-examples.md) | The worked examples the reports discuss, one record each in results/examples/worked_examples.json (paraphrase, graph, model numbers, lesson, tags), with flags where the numbers or the labels read wrong to a human; the source list for a blog post or the paper's figures | index, 2026-12-31; refitted weights for the flagged examples pending |
| [graph-decoder.md](graph-decoder.md) | A Transformer after the encoder's final token states that outputs the entity-relation graph, trained graph first with the encoder frozen, then read by the raters (staged; C and D configured, not run). (Stage A, five seeds: topic tags 0.775, predicate tags 0.736, argument arcs 0.767, above the frozen final-state probes and level with or above the best layer's; carriage not learned, relations retrieved poorly. Stage B seed 0: 0.368, level with the frozen text residual, 0.009 behind the vote-trained parser on that seed.) | stage A complete, stage B one seed, 2026-12-31 |
| [per-rater-datasets.md](per-rater-datasets.md) | Which public corpora release per-rater labels with rater ids and demographics, and could host the joint model? | reference, 2026-12-24 |
| [red-team.md](red-team.md) | How easily each system is fooled: character attacks, paraphrase, coded group names, adaptive attacks, a normalizer | *core*, first draft complete 2026-12-23; augmentation training and a learned normalizer open |
| [mhs-graph-heads.md](mhs-graph-heads.md) | Measuring Hate Speech from the graph: vote models, ordered probit and severity, linear to XGBoost | *core*, complete |
| [rater-types.md](rater-types.md) | Do raters differ in which edges count, or only in threshold? | complete |
| [rater-ideology.md](rater-ideology.md) | Which edges count more for liberal and conservative raters | complete |
| [judge-inference.md](judge-inference.md) | How many ratings identify a rater's type; what a pool survey costs | complete |
| [lh-type-pool.md](lh-type-pool.md) | Can Latent Hatred's majority labels carry a pool of MHS judge types? (No.) | complete |
| [labeling-progress.md](labeling-progress.md) | Graphing both corpora in entirety: stages, audits, the predictor | complete; tables regenerated by script |
| [routed-rounds.md](routed-rounds.md) | The routed labeling rounds, one record per round | complete; tables regenerated by script |
| [pilot-floor.md](pilot-floor.md) | The LLM's noise floor on its own graphs, cheaper arms, patch mode | complete |
| [graph-everything-plan.md](graph-everything-plan.md) | Cost of graphing everything, what a local predictor can take over | complete |

Directions not yet taken are in [../NEXT.md](../NEXT.md).

## Findings as they accumulated

Each paragraph is the summary written when the result came in, newest subjects first, with its report linked.
They are kept whole here because the front page compresses them.

**Reading the residuals on MHS, Wikipedia Talk and Latent Hatred: the raters' vote is in part lexical, and the graph as drawn is not**
([residuals.md](residuals.md)). Every rating is its own probit observation, so the residual is a comment's observed
yes share against the share predicted for its own raters, and the excess is the nats lost beyond a model that knew
the share. The costliest reading in the corpus is a slur in a post whose act is not hostile to the group it names:
raters 0.69 yes, the graph arm 0.27, 0.81 nats of excess per vote against 0.16 overall, 7.8% of the misfit from
1.5% of the ratings, found over the whole test set from Opus's own context notes, which gloss the word the graph
left out; 28 of the 50 worst ordinary comments, 35 with quoted and reclaimed uses. The fine-tuned text residual
recovers most of it (0.53), which is a large part of its 0.011 nats over the graph. Slur-bearing stated hostility
at Asian and Hispanic targets is read at 0.54 to 0.78 against 0.92 to 0.95 from hundreds of raters; bare
declarations of hatred get 30 to 60% yes and the pool predicts it. The split is placed on the threshold
(within-comment AUC 0.69 against 0.58 from the survey; threshold fifths monotone, axis fifths flat on the linking
comments). The rater term is worth 0.015 nats per vote, more with depth, and hurts 49% of raters, those whose yes
rate moves between their training and test votes. On Wikipedia Talk the omitted word is profanity and the finding
is the same: profanity with no hostile edge toward an individual is the costliest cell on attack (raters 0.61, pool
0.27, 0.51 nats per vote, ten times the rate, 18% of the excess from 1.9% of the ratings) and on toxicity (0.55
against 0.23), profanity beside a hostile edge is under-weighed by twelve to nineteen points, and a hostile edge
without profanity is read at its rate; the pool over-predicts hostility at absent parties and civil insults and
under-predicts shouted or sworn anger at an editor. At depth one vote in ten is cast against the comment's majority
and carries half the NLL; the rater term earns almost all its 0.038 nats per vote on attack on those votes, the deep
workers' worst votes are lapses their other votes do not predict, and on toxicity the term hurts 56% of the deepest
workers. On Latent Hatred, the one corpus with a consensus label and the one refutation that stands, the full edge
reading and Opus told the judge disagree on 19% of the test posts and evenly (417 to 375); the 0.03 of AUC is in the
ranking of the middle. Opus wins white grievance 71 to 19, because the graph draws advocacy of white identity as
supportive edges toward white people or a white nationalist cause, the pool weighs supportive edges at nothing, and
the annotators' code counts the advocacy as hate; the edges win threats 56 to 3 and immigration policy and
political insults the crowd labeled hate, which Opus predicts the crowd would not. What Opus knows that is not an
edge is the code and the crowd's departures from it. The fixes the residuals ask for are graph-side: a word-use
edge (slur or profanity, and its use) and a weight on the supportive edge toward a racial in-group, not a reader
parameter.

**The claim's tests: the explanation, the fine-tuned residual, the full edge reading of Latent Hatred, the group
term** ([report/explanations.md](explanations.md), [report/finetune-residual.md](finetune-residual.md),
[report/group-axis.md](group-axis.md), and the tested refutations in
[report/one-graph-many-readers.md](one-graph-many-readers.md)). The fine-tuned backbone put in as the joint model's
text residual beside Opus's edges gives 0.351 nats per vote, 0.011 below the backbone alone on every seed, with the
residual alone equal to the backbone: the edges add beside a text model trained on the same votes, and 0.351 is the
best vote model. The per-edge explanation, tested: twenty bootstrap refits put an interval as wide as itself on a
single edge's weight while carriage's ordering holds in all 20; between two raters of one comment the top edge's
term excludes zero in 12% of pairs and the threshold difference in 50%; over 4,234 pairs of held-out comments
whose graphs differ in one edge, the model's attribution to that edge is calibrated (1.07 of the observed effect),
a step of deniability on one edge moves the yes share 17 to 21 points against 11 to 14 predicted, and edges + text
predict the pair differences above text alone (0.726 against 0.695), though text alone beats the graph alone
(0.571). The
explanation holds between comments and not between raters at MHS's depth. The full edge reading of Latent Hatred's
crowd, one shared reader fitted to the labels, reaches 0.825 AUC (coarse edges 0.841, the 45 columns 0.835) against
Opus told who the judge is at 0.856; the gap does not close, though the graph adds 0.016 to Opus in a stack. On
D3CODE a rater term per target group is shrunk to nothing at 24 ratings per rater; read from demographics it
recovers a third to two fifths of the eleven-point regional miss on comments about Muslims, and only in an additive
form, since D3CODE's pool weighs edges at nothing. On Wikipedia Talk ([wikitalk.md](wikitalk.md)), with 500 to 600
workers at 100 or more ratings, K = 2, 4 and 8 rater dimensions are within 0.002 nats of a threshold and one axis on
toxicity, attack and aggression, the deepest workers gain the least from any rater term, and the group term is
shrunk to nothing again; a worker's threshold and axis fitted to the attack question alone read their aggression
ratings better than parameters fitted to aggression (1.75 of the gain carried), the reverse carries a fifth, and the
independently fitted thresholds correlate 0.4 and axes 0.6. The judge is a threshold and one axis at depth too, and
the parameters are partly the judge's and partly the question's. The corpus's worker ids do not name the same
people across its toxicity and attack files, so the toxicity-to-attack test is not available.

**One graph, many readers: the claim behind the joint model, stated so it can fail**
([report/one-graph-many-readers.md](one-graph-many-readers.md)). The graph (topics, relations, carriage,
deniability, valence, dimensions) is the text's, drawn once and the same for every judge; a label is a judge's
answer, and everything the judge contributes is a weight on each edge (the pool's), a position on the axes that
scale them, a threshold and the question's cutpoints. The joint model is that claim as a likelihood. It predicts
that weights do not travel while the graph does (MHS weights read Latent Hatred at 0.708 AUC against 0.775 for
coarse dimensions, and the same graphs refitted to D3CODE's raters led there), that a judge is low-dimensional
within a pool (one axis, no more, at 12 and 24 ratings per rater), that two judges' votes on one text differ by
their positions alone, and that another question reads other parts of the same graph (edges for hate, tone for
offensiveness). The worked figure: a linking comment with 786 held-out raters and four edges; two raters' gap of
0.87 in utility splits exactly into 0.11 from the edges, -0.17 from the axis and 0.93 from the threshold, and the
raters in fifths by threshold or by axis are ordered by both (observed yes rate 0.51 to 0.93 by threshold,
predicted 0.53 to 0.77). Against the claim: Opus told who Latent Hatred's annotators were predicts them at 0.857
with no labels, above its graph read by a crowd-fitted query (0.836), untested against the full edge reading;
what raters of one comment share beyond the graph is large (latent correlation 0.6); and the fine-tuned backbone
alone is 0.004 nats from the joint model with the edges. Five refutations are listed with the experiment that
would deliver each.

**No weight on the graph helps the text-plus-graph system** ([report/edge-weights.md](edge-weights.md)). Four ways to
put a strength on the edges, run 2026-12-24 on Latent Hatred's 80/10/10 protocol with the corpus fully graphed: a
multi-task fine-tune with the 45 feature heads beside the label head equals the plain fine-tune on the red team's
split (AUC 0.876 against 0.880) and beats it on the 80/10/10 splits (0.890 against 0.880; macro-F1 79.4 against 78.3,
its stack with the LLM graph 81.9, AmpleHate's published 81.9, which its released code gives as weighted F1:
amplehate.md), a gain to the text model, and is fooled by the same attacks; a local predictor's feature probabilities placed
beside the LLM's 0/1 graph lift a graph-only XGBoost by 0.022 AUC but add nothing once the fine-tuned text model is
in the stack (0.9049 against 0.9048), and alone keep +0.001 of the LLM graph's +0.025 over text; the free-text
relations of the edges, embedded and pooled, add at most +0.006 to the linear query and nothing to the stack; and
Opus asked for a 0-100 strength per edge on 1,000 test posts gives a number that is stated-against-implied and
deniability recoded (69 against 47; 69, 44, 19 by deniability) and changes the query by -0.003 AUC. The graph's
gain over text is the LLM's reading of the post, which no weight derived from the text or from the LLM's own
confidence adds to.

**A small model reaches the LLM's noise floor on the graph's edges and form, not on its dimensions, and the
context-note lexicon is the one piece of the LLM's reading that transfers** ([report/small-graph-model.md](small-graph-model.md)).
Two LLM graphs of the same 3,000 train posts differ on 3.31 of 45 features (ordinal dimensions 0.82, form 1.48,
implied edges 0.64, stated 0.36); the multi-task model's heads differ from the LLM by 5.1 to 5.8 on held-out
posts, at the floor on the edges and form and three times above it on the dimensions, and neither a lexicon,
603 node heads nor soft targets from the re-graphs move the dimensions. An Opus-built inventory of 637 target
nodes covers 76% of hostile edges; the node heads predict the LLM's named edges at precision 0.73 and recall
0.16 against the LLM's self-agreement of 0.79 / 0.67, learnable for the top 20 nodes only. Opus's canonical
lexicon of 3,400 recurring terms appended to the text leaves the label head unchanged and cuts the coded-name loss
to +15.8 points from +32.7, the first local model under +20, while losing the most when the group name is removed.
With any small model's graph the stack is 0.882 to 0.889 AUC against 0.904 with the LLM's; routing the 40% least
certain posts to the LLM beats random by 0.006 for the plain and soft-target models and reaches the LLM's number at
60%.

**Edge weights learned jointly with the raters are the best vote model, and they are a judge's weights**
([report/joint-rater-edges.md](joint-rater-edges.md)). Every Measuring Hate Speech rating is an ordered-probit read of
one utility: the comment's edges, each with a continuous weight from its inventory node, relation phrase and
carriage, scaled by the rater's position on a learned axis, plus the rater's threshold; ten survey items share it.
Five seeds, paired over test comments: 0.408 nats per vote from the graph alone against 0.412 for the boosted
probit with rater severity (-0.004 [-0.008, -0.000]), 0.364 with a text residual against 0.383 (-0.019 [-0.023,
-0.016]). With a shared draw per comment, integrated over its raters as the booster's probit integrates its own,
0.390 and 0.358 (-0.022 and -0.025, every seed); scored one vote at a time the lead is 0.03. The per-edge weight is
worth 0.048 nats over a weight per edge type (0.027 with the comment draw); deniability lowers it monotonically
(stated +0.11, highly deniable -0.03), supportive edges weigh -0.18. One rater dimension beats a threshold by 0.006
and more dimensions add nothing; demographics place a held-out rater only slightly (0.002 nats, once the spread of
individuals is kept). A Metropolis-within-Gibbs sampler over all 7,912 raters integrates the judges out (posterior
predictive 0.399 against 0.402 at the MAP). Carried to Latent Hatred with no label, the richer the weights the
worse the transfer (0.71 AUC, hard edges 0.73, coarse dimensions 0.78), and the MHS vote adds nothing to the Latent
Hatred stack.

**On a second corpus the joint model holds and the edges do not** ([report/joint-d3code.md](joint-d3code.md)).
D3CODE's 4,554 comments (offensiveness 0-4, 4,309 raters from 21 countries, 35 ratings each, region and moral
foundations per rater) were graphed with the v8 prompt and fitted the same way: 0.492 nats per vote against 0.506
for the booster with severity (-0.014 [-0.016, -0.012], every seed). The comment draw is worth 0.035 (MHS 0.018).
For offensiveness the edges add nothing to the graph's tone and harm dimensions (no edges +0.000, coarse edges
-0.001), counter-speech does not lower the reading, and the node weights correlate 0.39 with MHS's. Raters matter
five times more (a threshold is worth 0.098 nats); one axis adds 0.002 and tracks care (-0.44) and purity
(+0.44). Region and moral foundations place a new rater by 0.011 nats; the population reweighted to each region
predicts that region's verdicts on new comments at r = 0.99, missing only Arab-culture and Indian-sphere raters'
added sensitivity to comments about Muslims. D3CODE's coarse model reads Latent Hatred's crowd at 0.805 AUC with no
Latent Hatred label.

**Both corpora are fully graphed** ([report/labeling-progress.md](report/labeling-progress.md)). Every Latent
Hatred post (20,391 in the binary task plus 1,089 explicit) and every one of Measuring Hate Speech's 39,565
comments has an Opus 5.5 graph, with 35 audited rounds (12 Latent Hatred, 23 MHS) drawn by dqp, finished 2026-12-23
with no failed call. In every routed round the predictor's ranking found the hardest fifth of the pool, and its
level ran low by 0.2 to 0.5 wrong features until the last census, where predicted and actual met (1.48 / 1.47);
one linear map fitted on the audits corrects it to about 0.2 per round. Refitting on a census of a pool's easiest
residue made the holdout worse in three of four stages and helped only the census's own domain in the fourth.
The predictor ends at 3.82 wrong of 45 on its holdout (MHS 3.24, Latent Hatred 4.28, against the LLM's own repeat
disagreement of 3.3).

**Asked what the crowd said, Opus beats its own graph read by a crowd-fitted query; a fine-tuned text model beats
every zero-label system; the stack beats everything** ([report/final-assessment.md](report/final-assessment.md)).
On the 3,985 graphed posts of Latent Hatred's seed-0 test split, against the crowd's label: Opus 5.5 giving its own
verdict under the study's decisions AUC 0.810 / macro-F1 0.725; its v8 graph read by a probit fitted on 16,000 crowd
labels 0.836 / 0.748; Opus told who the annotators were and asked what their majority said 0.857 / 0.764, ahead of
the query by 0.021 AUC [0.010, 0.032] with no labels and landing on the crowd's base rate exactly; fine-tuned
ModernBERT-large 0.880 / 0.786; the text + graph stack 0.897 / 0.806. The question asked matters more than the
graph; the graph's case is reuse (query, rater types, severity, robustness), not accuracy over the model that drew
it. On MHS, asked how many annotators would call 2,000 test comments hate speech, Opus's estimate ties its graph read
by a fitted query (AUC against the majority 0.858 and 0.859; Spearman with the IRT severity 0.833 and 0.830) and
embeddings + graph beat both (0.908 and 0.856).

**MHS from the graph: the aleatoric probit family extends to severity and to XGBoost**
([report/mhs-graph-heads.md](report/mhs-graph-heads.md)). On experiment 1's splits and test comments (five seeds),
45 graph features through a boosted grouped probit predict the votes as well as boosted frozen embeddings (0.421
against 0.419 nats per vote) and below the best embedding head (0.394); embeddings + graph reach 0.396 and predict
which comments split clearly better (split AUC 0.793 against 0.770), and with the rater's leak-free severity at the
rating level 0.383, the best vote model here. A new ordered probit over no / unclear / yes (comment latent, shared
cutpoints) has a latent that orders comments with the dataset's IRT hate speech score at Spearman 0.80 from the
graph alone; a heteroscedastic Gaussian on that score reaches MAE 0.94 / Pearson 0.81 on every test comment from
embeddings + graph with no fine-tuning (0.84 / 0.87 on comments with three or more raters), against 0.861 / 0.839
published for a fine-tuned RoBERTa-Large.

**A judge can be read from their ratings, slowly, and the comment is worth four times the judge**
([report/judge-inference.md](report/judge-inference.md)). With the three MHS rater types fitted on 80% of raters, a
held-out rater's type posterior from all their 6 to 21 other ratings is worth 0.017 nats per rating over the pool
prior (0.024 with the shared comment term); it reaches a largest probability of 0.71 after 12 ratings and is stable
for 90% of raters by then, little moved by three. Knowing what the comment's other raters said is worth 0.062
nats. With the raters' types left latent, a hundred linked raters pin each of a pool's type shares to about 0.06
to 0.09, three hundred to 0.04 to 0.05; Latent Hatred's majority labels, with no rater ids, cannot pin them at all (report/lh-type-pool.md), and it releases no per-judge votes, so the
inference runs on MHS only.

**Rater ideology changes which edges count** ([report/rater-ideology.md](report/rater-ideology.md)). On all
52,577 Measuring Hate Speech ratings of the 3,417 graphed comments, with a comment effect and a rater
intercept in the model, per step toward liberal on the seven-step ideology scale:

- Deniable implied hostility toward a protected group counts more for liberal raters (+0.05 to +0.06 probit, z 3.0 to 3.4).
- Political extremism counts more for liberal raters (+0.08 to +0.10).
- Hostility toward institutions and abstract ideas counts more *against* hate for liberal raters (-0.08 to -0.12 and -0.05 to -0.07).
- The mildest harm pathway counts more for conservative raters (-0.14 to -0.17).
- Hostility toward criminal categories ("illegals") has no ideological gradient (+0.01, z 0.3).

The effect is real (two training splits agree; no rater-shuffled permutation matches it) and small (0.0003
nats per held-out rating), and it does not yet carry over to new comments. Refitted on 75,948 ratings of the
10,417 graphed comments after the routed rounds, every sign holds with standard errors a quarter smaller (deniable
implied hostility +0.04, z 3.1 to 3.2; institutions -0.05 to -0.06, z 2.6 to 3.6), no permutation null reaches the
observed effect on either holdout, and the gain on held-out ratings is 0.0011 nats.

**Rater types over the graph are real but mostly not ideological** ([report/rater-types.md](report/rater-types.md)).
On all 7,912 MHS raters and 75,948 ratings of 10,417 graphed comments, types with their own edge weights predict
held-out ratings and held-out comments better than types that differ only in threshold (0.5170 against 0.5180 and
0.4351 against 0.4378 nats per rating; one query 0.5287 and 0.4485). Three types carry to new comments: a mainstream
query (72%), one weighting empathy stance less and mobilization and extremism more (13%), and the readiest to call
hate (15%), each nearly flat across ideology. Gender adds nothing. With only the 300 drawn raters (5,069 ratings),
edge-weight types had overfitted past two types.

**Latent Hatred's crowd is not a mixture of MHS rater types, and a pool's type shares cannot be read from majority
labels** ([report/lh-type-pool.md](report/lh-type-pool.md)). Two raters of one MHS comment correlate about 0.6 on
the probit scale beyond what the graph explains (comment term sigma 1.24 to 1.28), and a model of majority-of-three
labels needs that term: without it a recovery test on MHS drops the mainstream type altogether. With it the type
shares come back to about 0.05 on simulated labels at Latent Hatred's size, but not from real MHS majorities (0.44 to
0.48 for the least ready type against 0.20). On Latent Hatred (five seeds) MHS's three types with a fitted pool and
shift reach test NLL 0.530 and AUC 0.783, against 0.480 and 0.828 for a probit on the same 13 graph features. Under
MHS's shares, which type a worker is carries 8% of a single vote's variance on a Latent Hatred post and the shared
comment term 32%; the types part most on threatening, ironic and inferiority posts, a reading carried from MHS
that Latent Hatred cannot score.

**The graph adds to the best text model on Latent Hatred** ([report/graph-vs-text.md](report/graph-vs-text.md)).
On the 3,985 graphed test posts (implicit hate against not hate), AUC / macro-F1:

| Model | AUC | macro-F1 |
|---|---|---|
| ModernBERT-large fine-tuned on the full train split (12,234 posts) | 0.880 | 0.786 |
| Graph only (45 features, XGBoost), cross-validated on ~3,200 posts | 0.840 | 0.751 |
| ModernBERT-large fine-tuned on the same ~3,000 posts | 0.834 | 0.739 |
| Fine-tuned logit + graph, probit | **0.897** | **0.806** |

With equal training data the graph matches a fine-tuned encoder; stacked on the fine-tuned model it adds
0.017 AUC [0.012, 0.023] and 0.02 macro-F1. On the literature's 80/10/10 protocol (three seeds, graph models
trained on 7,200 to 9,000 train-split graphs from the routed rounds), text + graph reaches 80.0 macro-F1 (sd 0.3)
against 78.3 for the text model, above every published system on that protocol except AmpleHate's 81.9 (a weighted
F1 by its released code, 78.5 macro-F1 retrained here: amplehate.md); the graph
alone with that many graphs stays 0.04 AUC below the text model.

**Predicting the graph from text needs fine-tuning, and follows a curve, not a threshold**
([report/graph-everything-plan.md](report/graph-everything-plan.md)). On the 7,712 graphed posts, frozen
ModernBERT-large embeddings with one logistic regression per feature get 6.5 of 45 features wrong per post
and do not improve from 500 to 6,000 training graphs; implied edges stay near chance, and the predicted
graph predicts the crowd label worse than the text alone (AUC 0.727 against 0.828 for the LLM's graph). A
fine-tuned ModernBERT-large with one head per feature gets 4.5 wrong at 6,114 graphs and loses about 0.55
per doubling (implied-edge AUC 0.52 -> 0.76 from 1,000 to 6,000). The hardest feature is the method's core,
deniable implied hostility toward protected groups (AUC 0.63 with 228 positives). Perplexity, n-gram
uniqueness and near-duplicate similarity route no better than random, and only 2.3% of ungraphed posts
are near duplicates of a graphed one. Graphing the rest costs about $405 on Opus 5.5 Batch or 14 hours on
the subscription lane.

**The LLM's noise floor is 3.3 of 45 features, low effort is free, and drafts do not anchor it**
([report/pilot-floor.md](report/pilot-floor.md)). Re-graphing 96 posts on the subscription lane through llm-labeling's
`LocalCampaign`: Opus 5.5 disagrees with its own earlier graphs on 3.28 of 45 features [2.79, 3.77]; at `effort low` 3.46
with 39% fewer output tokens; Sonnet 5.5 4.21; the local predictor 5.51 on the same posts. Patch mode (Opus corrects a
draft) saves 15% of output tokens and keeps only 6 to 8% of errors injected into the draft, while a 90%-right draft
raises agreement to 2.41. `dqp calibrate` on 68,760 predictor feature verdicts against the LLM's graphs: agreement
0.893, calibrated by confidence decile; routing by predicted error leaves 1.82 wrong at a 50% LLM budget against 2.41
random. Twelve routed rounds of 1,000 posts, drawn by `dqp draw` by predicted-error quintile and alternating Latent
Hatred with MHS comments of three or more raters, replaced the graph-everything pass ([report/routed-rounds.md](report/routed-rounds.md)):
19,712 graphs of record, the predictor at 4.17 wrong of 45 on a fixed holdout (from 4.86), implied-edge AUC 0.82 (from
0.735), routing at a 50% budget leaving 1.54 wrong against 2.09 random. In all twelve rounds the predictor's ranking of
the ungraphed posts was right and its level was overconfident by 0.2 to 0.7 features, a gap the holdout calibration
cannot see and the routed audits measure. Pooling fourteen audits, that gap is a near-uniform tenth in every stratum
on both corpora with no trend across rounds; a per-stratum ratio fitted on the other rounds predicts a held-out round
three times more accurately than no correction, and the draw now carries the corrected cost (`audit_calibration.py`).

Three experiments on implicit hate speech:

1. **Predicting disagreement.** Can a classifier predict when human raters will split? Point-mass,
   soft-label, beta-binomial and probit heads on Measuring Hate Speech.
2. **LLM labels in place of human ones.** ModernBERT-large trained on human labels, on an LLM's labels,
   and on LLM labels after relabeling rounds, all scored against human labels on Latent Hatred.
3. **Robustness.** Recall and false-positive changes under misspelling, paraphrase and coded
   substitution ([report/red-team.md](report/red-team.md)). The LLM-drawn graph shrugs off every
   character attack, fixed or picked adaptively against the fine-tune, and paraphrase, with no
   normalizer; it reads coded group names (misses halve). Fine-tuned ModernBERT-large and the local graph
   predictor lose up to 37 and 21 points of recall to adaptive character attacks, which a rule
   normalizer takes back at no clean-text cost, but lose 16 to 41 points to coded names, which nothing
