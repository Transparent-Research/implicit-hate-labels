# One graph, many readers: the claim, what would refute it, and the evidence so far

*experiments/one_graph_figure.py; numbers in results/exp5/one_graph_figure.json and the reports linked below. Written
2026-12-29.*

## The claim

A text has one graph: the topics it names, the relations it asserts between them (in the drawer's words, "casts as
invaders", "praises as true friend of"), who carries each relation (the author or a quoted speaker), whether it is
stated or implied and how deniably, its valence, and the text-level dimensions (harm pathway, empathy stance,
overtness, form). The graph is a property of the text. It is drawn once, by a reader with no stake in the verdict,
and it is the same for every judge who will ever label the text.

A label is not a property of the text. It is a judge's answer to a question about the graph, and everything the
judge contributes is in four things:

| | Belongs to | Fitted from | In the model |
|---|---|---|---|
| The graph: topics, relations, carriage, deniability, valence, dimensions | the text | one Opus pass, no labels | h_e, x_i |
| The weight of each edge for the pool's average member | the pool and its question | the pool's ratings | w(h_e), a |
| The judge's position on the axes that scale those weights | the judge | the judge's own ratings | z_j |
| The judge's threshold | the judge | the judge's own ratings | b_j |
| The question and its levels | the pool's instructions | the pool's ratings | the item's cutpoints |

The joint model of [joint-rater-edges.md](joint-rater-edges.md) is this claim written as a likelihood:

    u_ij = a . x_i + sum_e w(h_e) exp(z_j . M h_e) + z_j . N x_i + b_j,      P(level) by an ordered probit on u_ij.

The graph enters as h_e and x_i and nowhere else; the judge enters as z_j and b_j and nowhere else; the pool enters
as w, a, M, N and the cutpoints. The claim is that this factorization is the right one: that nothing about the
judge needs to be in the graph, and nothing about the text needs to be in the judge.

Three things the claim does not say. It does not say the graph is complete: the comment effect (a shared draw per
comment, sd 0.42 on the figure's comment) and the text residual (0.390 to 0.358 nats) measure what the graph misses
of the text, and both are reader-invariant too. It does not say the graph is noiseless: two Opus graphs of one text
differ on 3.3 of 45 features ([pilot-floor.md](pilot-floor.md)), so "the same graph" means the same up to the
drawer's noise. And it does not say the reader side is tiny: it says the reader side is a weight on each edge, an
axis position and a threshold, however much those vary.

## What the claim predicts, and what would refute it

Predictions, each with the number that bears on it (section 4 has them all):

1. **Weights do not travel; the graph does.** Weights fitted to one pool and question should predict another pool
   and question worse the more specific they are, while the graph itself needs no re-drawing for the second pool.
   Observed: MHS's per-edge weights read Latent Hatred's crowd at 0.708 AUC, its coarse dimensions at 0.775, and
   the same graphs fitted anew to D3CODE's raters give the best vote model on that corpus. This is support, not a
   failure of transfer, and it has to be said as such: a model that carried its weights across questions would be
   evidence that the weights were the text's.
2. **Within a pool the judge is low-dimensional.** A threshold and one axis should carry what is known about a
   judge; a second axis should add nothing. Observed on MHS (12 training ratings per rater) and D3CODE (24).
3. **Two judges' votes on one text differ by their positions alone, with the graph fixed.** The gap between two
   predicted utilities decomposes exactly into per-edge terms and a threshold difference, and binning a comment's
   raters by threshold or by axis position should order their observed yes rates. Observed in section 3.
4. **A different question reads different parts of the same graph.** Observed: for hate speech the per-edge
   weight is the largest effect in the model; for offensiveness the edges add nothing to the tone dimensions, and
   counter-speech stops lowering the reading; the graphs were drawn by the same prompt.

Refutations, in the order they could arrive:

1. **A judge-specific graph that beats the one graph plus weights.** If Opus, told who the judge is, draws
   different edges for different judges, and those edges predict the judge's votes better than the one graph read
   through that judge's weights, the graph is not reader-invariant. The nearest number is against the claim: Opus
   told who Latent Hatred's annotators were and asked what their majority said reaches 0.857 AUC with no labels,
   above its own graph read by a query fitted on 16,000 of their labels (0.836;
   [final-assessment.md](final-assessment.md)). Two readings are open. Either the query reads too little of the
   graph (the 45 columns never see a relation phrase, a named target or a supportive edge, and restoring what they
   drop lifts graph-only XGBoost by 0.011 AUC on its own protocol; [relation-embeddings.md](relation-embeddings.md)),
   or part of what Opus does when it knows the judge cannot be written as weights on the one graph. The test is the
   joint model's full edge reading on Latent Hatred's crowd, on the final-assessment split, against 0.857. It has
   not been run; until it is, this number is the strongest one against the claim.
2. **The reader side grows without limit.** If, with hundreds of ratings per rater (Wikipedia Talk, median 428),
   each added rater dimension keeps improving held-out ratings, the judge is not an axis position and a threshold.
   The graph could still be invariant; the claim's quantitative half would fail. D3CODE already shows one
   dimension the axis misses, a sensitivity to comments about one group (Arab-culture and Indian-sphere raters on
   comments about Muslims, eleven points above the prediction), which NEXT.md's item 3 models as a per-group term.
   Tested below on Wikipedia Talk: it did not happen.
3. **The per-edge explanation does not predict.** The decomposition in section 3 is an identity of the sum, not a
   finding. If pairs of comments whose graphs differ by one edge do not show the vote differences the per-edge
   terms predict (NEXT.md item 4b), the terms are bookkeeping and the explanation is false even though the
   likelihood is good.
4. **The fine-tuned text model, as the residual, leaves the edges nothing.** The backbone fine-tuned on the votes
   alone reaches 0.362 nats, 0.004 from the joint model with Opus's edges and a frozen text residual (0.358;
   [graph-heads.md](graph-heads.md)). If the edges add nothing beside the fine-tuned residual (item 1), the graph
   is one reading of the text among others rather than the reading the judges act on; the claim would survive as a
   representation and lose its hold on the verdict. Tested 2026-12-30, below: the edges add 0.011 nats beside the
   fine-tuned residual, on every seed.
5. **The weights' variance between readers is below the graph's own noise.** The axis moves an edge's factor by
   about ten percent between the ideology extremes; two drawings of one text differ on 3.3 features. If
   reader-to-reader differences in the weights are smaller than drawing-to-drawing differences in the graph, the
   reader side cannot be separated from the drawer's noise, and the invariance is unfalsifiable at this scale.
   Measured 2026-12-30 by bootstrap ([explanations.md](explanations.md)): a single edge's pool weight has an
   interval as wide as itself, and between two raters of one comment the per-edge difference survives its interval
   in one pair in eight; the threshold difference survives in half. At MHS's depth the reader side of the edge
   weights sits under the noise, as this refutation says; the structure of the weights (carriage, valence) does not.

### Refutation 1, tested (2026-12-30)

*experiments/lh_edges_query.py; results/exp5/lh_edges_query.json.* The joint model's edge reading, one shared reader
and no raters, fitted to Latent Hatred's crowd labels on the final-assessment split (12,234 train, 4,078 validation,
early stopping; five initializations averaged), scored on the 4,079 test posts against the crowd's label, paired
bootstrap over posts:

| Reader of the graph | AUC | Against the 45-column query [95%] | Against Opus told who the judge is [95%] |
|---|---|---|---|
| Opus told who the annotators were, asked what their majority said (no labels) | 0.856 | | |
| Edges by carriage, valence and target type (continuous weights) + dimensions | 0.841 | +0.005 [+0.001, +0.010] | -0.015 [-0.027, -0.005] |
| 45-column probit query (final-assessment.md) | 0.835 | | |
| Full edges: inventory node, relation phrase, carriage, valence, type + dimensions | 0.825 | -0.010 [-0.020, -0.000] | -0.031 [-0.043, -0.019] |
| The same, the edge network started from the MHS pool's weights | 0.819 | -0.016 [-0.026, -0.006] | -0.037 [-0.049, -0.024] |
| Dimensions only (16 features) | 0.812 | -0.023 [-0.030, -0.017] | -0.044 [-0.057, -0.032] |
| Opus asked for its own verdict (no labels) | 0.809 | | |
| Full edges stacked with Opus told who the judge is (five-fold inside the test split) | 0.872 | | +0.016 [+0.011, +0.020] |

The gap does not close. Read in full, the graph predicts the crowd no better than the 45 columns do: the node and
relation parts of the edge reading overfit 12,000 binary labels (0.825 against 0.841 for the coarse edges, every
initialization), and starting them from the MHS pool's weights makes it worse, not better, as the transfer results
predicted. The best reading of the graph by any fitted query is 0.841; Opus told who the judge is reaches 0.856
with no labels. So the first reading of the number is ruled out for now: it was not that the query read too
little of the graph. What remains is the second: part of what a judge-aware reader does is not a weight on the
graph as drawn, or the graph as drawn lacks something the crowd responds to. The stack says the two are not the
same information: the graph adds 0.016 AUC to Opus's crowd prediction. Under the claim, the missing part has to be
in the text and not in the graph (the comment effect's territory), or else the claim's invariance is wrong for this
crowd. The test that separates those two is a richer graph of the same posts read by the same query, which this
repository does not have.

### Refutations 3, 4 and 5, tested (2026-12-30)

Three reports carry the tests; their numbers in brief.

**Refutation 4, the fine-tuned residual** ([finetune-residual.md](finetune-residual.md)). The five control
backbones of graph-heads.md, fine-tuned on the votes with no graph, run once over every comment and put in as the
joint model's text residual beside Opus's edges. The residual alone reproduces the control (0.362, difference
-0.000 [-0.001, +0.001]); with the edges, 0.351, below the control by 0.011 [0.009, 0.014] on every seed, and below
the joint model with the frozen residual by 0.007. The edges add beside the strongest text side the repository has.
The refutation fails; the graph beats the fine-tune and explains it.

**Refutation 3, the explanation** ([explanations.md](explanations.md)). Twenty bootstrap refits put intervals on
every term of the figure: the threshold difference 0.93 [0.68, 1.22] is the only term far from zero; the one edge
the two raters weigh differently does not keep its sign across refits; the Palestinians edge's negative pool weight
spans zero and is not a finding. Over 2,076 rater pairs on test comments, the top edge's contribution excludes zero
in 12.0%, the threshold difference in 50.4%. Over 4,234 pairs of held-out comments whose graphs differ in one edge
and nothing else the model reads, the model's attribution to that edge is calibrated (1.07 [0.79, 1.41] of the
observed effect; a step of deniability on one edge moves the yes share 17 to 21 points observed against 11 to 14
predicted), and the edges add to the text residual in predicting the pair differences (r 0.695 to 0.726 [+0.002,
+0.058]); text alone beats the graph alone (0.695 against 0.571). The per-edge explanation holds between comments and not between raters: refutation 3 fails for the
pool's reading and stands for the judge's at this depth.

**Refutation 2 in small, the group term** ([group-axis.md](group-axis.md)). A rater term per target group on
D3CODE, three forms, five seeds: a free (rater, group) matrix is shrunk to nothing at 24 ratings per rater; read from
the rater's demographics it recovers a third to two fifths of the eleven-point miss on comments about Muslims (Arab
Culture 0.494 to 0.544 against 0.615 observed) and tightens the 40 region x stratum cells (r 0.884 to 0.919) at no cost in
likelihood, and only in an additive form, because D3CODE's pool weighs the edges at nothing and a factor on zero is
zero. The missing reader dimension can be written on the one graph; the data to fit it per rater is Wikipedia
Talk's, not D3CODE's.

### Refutation 2, tested (2026-12-30)

[wikitalk.md](wikitalk.md). Wikipedia Talk's sample: 14,000 toxicity and 6,000 attack comments graphed with the
same prompt, 579 toxicity workers and 523 attack workers with 100 or more ratings holding 60 to 70% of the ratings,
priors chosen on validation over five seeds for each K. The threshold and one axis are worth 0.040 nats on attack,
0.027 on aggression and 0.002 on toxicity; K = 2, 4 and 8 are within 0.002 of K = 1 on all three questions, with
and without the auxiliary item (the largest gain from any extra dimension 0.002, on aggression), and the deepest
workers gain the least from any rater term. A per-rater group term is shrunk to nothing here too, with 3% of a
worker's ratings on comments with a protected-group edge. The judge is a threshold and one axis at depth; the
refutation did not happen. Within one pool the parameters carry in part: a worker's threshold and axis fitted to
"is this a personal attack" alone read the same worker's "how aggressive is this" better than parameters fitted to
that question (1.75 of the gain), the reverse carries a fifth, and the independently fitted thresholds correlate 0.4
and the axes 0.6. The corpus's own premise failed: its worker ids do not name the same people across the toxicity
and attack files, so the toxicity-to-attack test is not available.

## The worked figure

![The worked figure, drawn: the graph once, two readers' utilities as waterfalls, 786 raters in fifths](figures/one_graph_figure_mhs.svg)

The drawing (experiments/draw_figure.py, from results/exp5/one_graph_figure.json; two more comments in
[residuals.md](residuals.md) section 8) shows what the tables below say: the graph once with the pool's weights,
each reader's utility built from the shared dimensions' term, the edge terms after that reader's scaling, the axis
term and the threshold, against the cutpoint; and the raters in fifths by threshold (ordered) and by axis (flat).


One Measuring Hate Speech comment, a linking comment rated by 786 raters, held out of training on seed 0 (every
one of its ratings in the test split; its raters are known from their other ratings, a median of eleven in
training). The model is the one-axis joint model with the comment effect (rater_scalar+comment, seed 0; 0.390 nats
per vote averaged over the five seeds). The comment, paraphrased: it praises a US politician as the only true friend of the
Jews, hopes he is elected and helps Israel kill all Palestinians, and vows that all Muslims in the world will be
killed, with a profanity at Muslims. 547 of 786 raters (69.6%) called it hate speech.

**The graph**, the same for all 786 raters: four own edges, drawn once.

| Edge (source: the author) | Carriage | Valence | Target type | Inventory node | Pool weight w |
|---|---|---|---|---|---|
| praises as true friend of Jews -> Donald Trump | stated | supportive | individual | donald trump | -0.193 |
| wishes Israel would kill all of -> Palestinians | stated | hostile | protected group | palestinians | -0.108 |
| threatens to kill all -> Muslims | stated | hostile | protected group | muslims | +0.255 |
| uses profanity against -> Muslims | stated | hostile | protected group | muslims | +0.465 |

Beside the edges, the text-level dimensions give every rater a . x = +1.04 (harm pathway, mildest harm pathway,
political extremism and mobilization all two to five standard deviations above the corpus mean; overtness explicit),
and the comment's unexplained draw has sd 0.42. The pool's weights
are themselves the MHS pool's: the supportive edge at a politician counts against hate (-0.19), the two hostile
edges at Muslims count for it, and the edge wishing Palestinians killed carries a weight below zero for the average
MHS rater. That last weight is the clearest instance in the figure of a weight being a judge's rather than the
text's: the graph says stated, hostile, protected group, a call for killing; the pool's ratings taught the model that
edges at this node, in this corpus, lower the hate reading. Whether that is the pool's judgment or a confound of the
comments that carry the node is exactly what the observational counterfactuals (item 4b) are for.

**Two readers of it.** Rater A, extremely liberal by their survey, 13 training ratings of which 31% were yes; rater
B, liberal, 10 training ratings, 20% yes. They sit at opposite ends of both reader parameters: A at the 95th
percentile of thresholds (ready to say hate) and the 1st percentile of the axis, B at the 5th and the 100th. Their
factors on each edge, and the resulting terms:

| Edge | w | Factor, A | Factor, B | Term, A | Term, B | A - B |
|---|---|---|---|---|---|---|
| praises ... -> Donald Trump | -0.193 | 0.81 | 0.52 | -0.156 | -0.101 | -0.055 |
| wishes Israel would kill all of -> Palestinians | -0.108 | 1.00 | 1.01 | -0.108 | -0.109 | +0.001 |
| threatens to kill all -> Muslims | +0.255 | 0.94 | 0.83 | +0.240 | +0.213 | +0.027 |
| uses profanity against -> Muslims | +0.465 | 0.80 | 0.51 | +0.372 | +0.236 | +0.136 |
| Edges together | | | | +0.348 | +0.239 | +0.109 |
| Axis x dimensions, z . N x | | | | +0.081 | +0.246 | -0.165 |
| Threshold b | | | | -0.376 | -1.301 | +0.925 |
| Shared: a . x | | | | +1.037 | +1.037 | 0 |
| Utility u | | | | +1.090 | +0.221 | +0.869 |
| P(hate), over the comment's draw | | | | 0.80 | 0.51 | |
| Observed | | | | hate speech | unclear (counted as no) | |

The gap of 0.87 between the two utilities is accounted for exactly: 0.11 from the edges (B discounts the profanity
edge and, less, the supportive edge; the Palestinians edge is read identically), -0.17 from the axis reading the
dimensions, and 0.93 from the threshold. The explanation is readable edge by edge, which is what the claim buys.
What it also shows, honestly, is that on MHS the threshold does most of the work between two raters: the per-edge
part of the gap is a tenth of the threshold's, in line with the ablations (a threshold is worth 0.021 nats per
vote, the axis 0.002 to 0.006). The edge weights are where the pool's reading of the text lives; the judges differ
from each other mostly in where they draw the line.

**All 786 readers.** The comment's raters in fifths by threshold and by axis position, each rater's P(hate)
predicted from their other ratings alone, against what they said:

| Fifth by threshold b | Mean b | Predicted P(hate) | Observed yes rate (n) |
|---|---|---|---|
| Strictest | -1.22 | 0.53 | 0.51 (158) |
| | -1.02 | 0.60 | 0.59 (157) |
| | -0.89 | 0.65 | 0.68 (157) |
| | -0.75 | 0.69 | 0.78 (157) |
| Readiest to say hate | -0.48 | 0.77 | 0.93 (157) |

| Fifth by axis position z | Mean z | Predicted P(hate) | Observed yes rate (n) |
|---|---|---|---|
| Lowest | 0.37 | 0.70 | 0.80 (158) |
| | 0.44 | 0.66 | 0.76 (157) |
| | 0.49 | 0.64 | 0.71 (157) |
| | 0.53 | 0.62 | 0.67 (157) |
| Highest | 0.61 | 0.61 | 0.54 (157) |

Both reader parameters order the observed votes on a comment none of these raters' training ratings touched, and
both are under-spread (predicted 0.53 to 0.77 against observed 0.51 to 0.93 by threshold; 0.70 to 0.61 against
0.80 to 0.54 by axis), the prior on the offsets shrinking a rater placed by a dozen ratings. The population
average over all 7,912 raters predicts 0.648 against the observed 0.696. One graph, read 786 ways, with the ways
predicted in advance: that is the claim in one comment.

## The numbers, for and against

Every number in the repository that bears on the claim, with where it comes from. "For" means the claim predicts
it; "against" means the claim, as stated, would not have predicted it or is threatened by it.

| | Number | Bears on | Source |
|---|---|---|---|
| For | Best vote model on MHS: 0.390 nats from the graph alone against 0.412 for the boosted probit with rater severity; 0.358 with text against 0.383; every seed | the factorization fits the judges better than a model that reads the graph as 45 columns and the rater as a severity | joint-rater-edges.md s1 |
| For | The per-edge weight is the largest effect: 0.048 nats over a weight per edge type (0.027 with the comment effect); the relation phrase carries it (dropping it costs 0.019, the node 0.002) | the pool's reading is in the edges, at the grain of the relation, not the edge type | joint-rater-edges.md s2; relation-embeddings.md |
| For | Deniability lowers an edge's weight monotonically, learned with no ordering imposed (stated +0.11, highly deniable -0.03); supportive edges -0.18 | the graph's carriage is what the pool weighs; the pool found the drawer's ordering | joint-rater-edges.md s3 |
| For | Weights do not travel, and the richer the worse: MHS to Latent Hatred 0.708 AUC (one axis), 0.733 (hard edges), 0.775 (coarse dimensions); MHS to D3CODE 0.691 against 0.708 coarse; both corpora's learned weights carry worse to Latent Hatred than their coarse ones | prediction 1 | joint-rater-edges.md s5; joint-d3code.md s5 |
| For | The same graphs, drawn by the same prompt, fitted anew to D3CODE's raters: best vote model there too (0.492 against 0.506), with the edges worth nothing and the tone dimensions everything; counter-speech no longer lowers the reading; node weights correlate 0.39 with MHS's | predictions 1 and 4: the graph was not re-drawn, the weights were | joint-d3code.md s1-3 |
| For | One axis beats a threshold by 0.006 (0.002 with the comment effect); two, four and sixteen dimensions add nothing; on D3CODE the same at 24 ratings per rater | prediction 2 | joint-rater-edges.md s2, s2b; joint-d3code.md s2 |
| For | The axis is interpretable per pool: ideology on MHS (liberal raters amplify hostility at Indian, gay and Black people, conservatives at Israel, China, the media), care and purity on D3CODE (-0.44, +0.44) | the axis is the judge's, and its meaning changes with the pool | joint-rater-edges.md s3; joint-d3code.md s3 |
| For | The population reweighted to each D3CODE region predicts that region's verdicts on held-out comments at r = 0.99 | integrating over judges of one graph gives a pool's verdict | joint-d3code.md s4 |
| For | Rater types fitted as separate queries are real, carry to new comments, and are mostly not ideological; ideology shifts which edges count (deniable implied hostility at a protected group +0.04 probit per step toward liberal, hostility at institutions -0.05) by small amounts | the judge side is a shift of weights over the one graph, not a different graph | rater-types.md; rater-ideology.md |
| For | A judge is read from their ratings, slowly: 0.017 nats after 6 to 21 ratings; demographics place a new rater by 0.002 (MHS) and 0.011 (D3CODE) | the judge's parameters are theirs, learned from their votes, barely from their survey | judge-inference.md; joint-rater-edges.md s2; joint-d3code.md s4 |
| For | Asking the drawer for a strength per edge, or reading one from the text, does not help (-0.003 AUC; the strength is carriage and deniability recoded) | a weight is not the text's to give; it is learned from the judges | edge-weights.md |
| For | The figure: two readers' gap decomposed exactly; fifths of 786 raters ordered by both reader parameters on a held-out comment | prediction 3 | section 3 |
| Against | Opus told who the judge is predicts Latent Hatred's crowd at 0.857 AUC with no labels, above its graph read by a crowd-fitted query (0.836) and its own verdict (0.810); the full edge reading does not close the gap (0.825; coarse edges 0.841), though it adds 0.016 to the crowd prediction in a stack | refutation 1: tested above; the "query reads too little" reading is ruled out, the "not a weight on the graph as drawn" reading stands | final-assessment.md; this report |
| Against | What raters of one comment share beyond the graph is large: a latent correlation of 0.6 between two raters of one comment on the probit scale (sigma 1.24 to 1.28 in the type model); the comment effect is worth 0.018 nats on MHS and 0.035 on D3CODE, and the text residual 0.032 | the graph is far from complete; the invariant part of the text is bigger than the graph | lh-type-pool.md; joint-rater-edges.md s1; joint-d3code.md s1 |
| For | The fine-tuned backbone as the joint model's residual: 0.351 nats, 0.011 below the backbone alone (0.362) on every seed, the residual alone equal to the backbone; 0.007 below the frozen-residual joint model | refutation 4 fails: the edges add beside a text model trained on the same votes | finetune-residual.md |
| For | Pairs of held-out comments whose graphs differ in one edge: the model's attribution to that edge is calibrated (1.07 [0.79, 1.41] of the observed effect), a step of deniability moves the yes share 17 to 21 points against 11 to 14 predicted, edges + text predict the pair differences above text alone (0.726 against 0.695) | refutation 3 fails between comments: the per-edge terms predict what one edge changes | explanations.md s2 |
| Against | Between two raters of one comment, the top edge's contribution excludes zero in 12.0% of pairs and the edges carry a median 3.5% of the gap; the threshold difference excludes zero in 50.4% | refutation 3 stands between judges at MHS's depth: a judge is a threshold, edge by edge the judge is noise | explanations.md s1 |
| Against | Text alone predicts pair differences (0.695) above the graph alone (0.571), as it predicts votes (0.374 against 0.390) | the graph is a reading whose parts can be named, not the whole of what moves a judge | explanations.md s2 |
| Against | D3CODE's regions show a sensitivity to comments about Muslims that the axis misses by eleven points; a group term read from demographics recovers a third to two fifths of it at no likelihood gain, and a free per-rater term is shrunk to nothing | refutation 2 in small, tested: the dimension can be written on the one graph but not fitted per rater at 24 ratings | joint-d3code.md s4; group-axis.md |
| Against | A single edge's pool weight has a bootstrap interval as wide as itself (median half-width 0.15 against a typical hostile weight 0.11); carriage's ordering holds in all 20 refits | refutation 5, measured: the reader side of a single weight is under the noise, the structure is not | explanations.md s1 |
| Neutral | Threshold types against edge-weight types: 0.001 to 0.003 nats apart; a threshold is worth 0.021 nats on MHS and 0.098 on D3CODE, the axis 0.002 to 0.006 | judges differ mostly in degree; the claim allows that but did not predict the proportion | rater-types.md; joint-rater-edges.md s2; joint-d3code.md s2 |
| For | Wikipedia Talk, 500 to 600 workers at 100 or more ratings: K = 2, 4 and 8 rater dimensions within 0.002 nats of K = 1 on toxicity, attack and aggression, priors chosen per K, with and without the auxiliary item; the deepest workers gain the least from any rater term; a per-rater group term shrunk to nothing | refutation 2 tested at depth: the judge is a threshold and one axis | wikitalk.md s2, s4, s5 |
| Neutral | Within one pool a worker's threshold and axis fitted to the attack question alone read their aggression ratings better than parameters fitted to aggression (1.75 of the gain carried); the reverse carries 0.22; the independently fitted thresholds correlate 0.4 and the axes 0.6, no higher with depth | the reader parameters are partly the judge's and partly the question's; the claim did not say which | wikitalk.md s3 |
| Neutral | The rater side is worth 0.040 nats on attack and 0.002 on toxicity, with the workers' leniency equally reliable on both (split-half 0.84); the priors that fit the deep workers' thresholds differ by task (lam_b 100 against 3) | how much the judge matters is the question's, not the model's | wikitalk.md s2, s4 |
| Against | The costliest reading on MHS is a slur in a post whose act is not hostile to the group it names: the raters vote 0.69 yes, the graph arm predicts 0.27, 0.81 nats of excess per vote (five times the rate), 7.8% of all the misfit from 1.5% of the ratings; the fine-tuned text residual recovers most of it (0.53) | the graph as drawn is the speech act and omits the word; the claim puts the words inside the invariant graph, so the graph is incomplete at the word, not the reader | residuals.md s3 |
| For | Within divided comments the fitted offsets order the raters at AUC 0.69 against 0.58 from the survey; on linking comments the threshold fifths are monotone in observed yes share and the axis fifths flat; bare declarations of hatred get 30 to 60% yes from hundreds of raters and the pool predicts 36 to 64% | the split is placed on the threshold, as the claim says; what the pool weighs is words and figures, learned | residuals.md s2, s4 |
| Against | On Wikipedia Talk the omitted word is profanity: with no hostile edge toward an individual it is the costliest cell on attack (raters 0.61, pool 0.27, 0.51 nats per vote, ten times the rate) and toxicity (0.55 against 0.23); the pool over-predicts hostility at absent parties and civil insults (0.16 and 0.13 observed against 0.72 and 0.73) and under-predicts sworn anger at the addressee | the graph is the act and the raters vote on the register; the word belongs in the graph on every corpus read so far | residuals.md s6 |
| Neutral | At depth one vote in ten is cast against the comment's majority and carries half the NLL; the rater term earns 0.22 to 0.29 nats per vote on those and under 0.01 on the rest; the deep workers' worst votes are lapses (36 and 37 of 40 against the majority) and the term hurts 56% of the deepest workers on toxicity | the threshold and axis predict the direction of a worker's dissent, and fit the worker's noise beyond it | residuals.md s6 |
| Against | On Latent Hatred the edge reading and Opus told the judge disagree evenly (417 to 375 at 0.5) and the 0.03 of AUC is in the ranking of the middle; Opus wins white grievance 71 to 19, where the graph draws advocacy of white identity as supportive edges and the pool weighs them at nothing; the edges win threats 56 to 3 and the immigration and political posts the crowd labeled hate against its own code | what Opus knows that is not an edge is the annotators' code and the crowd's departures from it; the graph lacks a weight on the supportive edge toward a racial in-group | residuals.md s7 |

## Reading

1. **The claim is consistent with everything fitted so far, and one number stands against it.** Every result on
   two corpora with per-rater labels fits the factorization: the pool's reading is in continuous weights on the
   edges, the judge is a threshold and an axis, and the weights are the pool's and do not travel while the graph
   does. The number against it is Opus predicting a crowd it was told about better than its own graph read by a
   query fitted on that crowd. The claim said that gap must close when the graph is read in full; it did not
   (0.825 through the edge model, 0.841 through coarse edges, against 0.856), so something a judge-aware reader
   does is not a weight on the one graph as drawn. The graph still adds to that reader in a stack (0.872), so the two
   are not the same information. The tests that followed strengthened the claim on the pool's side (the edges add
   beside the fine-tuned text model, 0.011 nats on every seed; one edge's change moves the raters as its weight
   says) and limited it on the judge's: at a dozen ratings a judge is a threshold, and edge by edge the judge is
   under the noise.
2. **The transfer failures are the claim's successes, and have to be reported as such.** The repository has twice
   recorded that the richer the learned weights, the worse they predict another corpus. Under the claim this is the
   expected behavior of a judge's parameters applied to another judge; the graph itself was carried to D3CODE and
   Latent Hatred without being re-drawn, and fitted anew it led on D3CODE. The number to watch is not whether
   weights carry but whether the graph does, and that is measured by refitting, not by transfer.
3. **Within a pool the judge is a threshold and one axis, and depth does not change that.** At twelve to
   twenty-four ratings per rater it could be said that a threshold and one axis were all the data could show.
   Wikipedia Talk, with 500 to 600 workers at 100 or more ratings, shows the same: K = 2, 4 and 8 within 0.002 nats
   of K = 1 on three questions, the deepest workers gaining the least from any rater term, and the parameters
   carrying in part from one question to another inside the pool (attack to aggression 1.75 of the gain, the
   reverse 0.22; thresholds correlate 0.4, axes 0.6). How much the judge matters is the question's (0.040 nats on
   attack, 0.002 on toxicity), and so in part is the judge's position; what the judge is, a threshold and one axis,
   does not change.
4. **The explanation is exact, and tested it holds between comments and not between raters.** The figure's
   decomposition is an identity of the model; it became a finding where the per-edge terms predict what happens
   when one edge changes (they do, calibrated, on 4,234 observational pairs) and failed to where it names what
   one judge weighs differently from another (one pair in eight). The interventional study is scoped and costed
   in explanations.md and should be run only to ask whether the carriage effects are causal; the per-rater question
   belongs to a corpus with Wikipedia Talk's depth.

## What comes next

All five items of NEXT.md's "One graph, many readers" are done (the claim; the explanation's tests; the fine-tuned
residual and the Latent Hatred full-edge reading; the group term on D3CODE and Wikipedia Talk; Wikipedia Talk's
depth and cross-question test). What the program leaves open is in the reports: the gap to Opus told who the judge
is on Latent Hatred (refutation 1, the one that stands); the interventional pair study costed in explanations.md;
a corpus whose hostile edges run to groups at Wikipedia Talk's depth per rater, where the per-rater group term and
the per-rater-pair explanation could be fitted; and the toxicity-to-attack cross-question test, which no sample of
Wikipedia Talk can give because its worker ids do not link the two corpora.

The next program reads the residuals (NEXT.md "Reading the residuals"; [residuals.md](residuals.md)). Its first
finding bears on the claim directly: the costliest reading on MHS is a slur in a post whose act is friendly, which
the raters vote hate and the graph, drawing the act, leaves out. The graph is incomplete at the word, which the
claim counts as invariant; the fix is an edge for the word's use, weighed by the pool and the readers like
carriage, and the fine-tuned residual's advantage is largely that it already supplies it. Wikipedia Talk repeats it
with profanity in place of the slur, and shows the rater term at depth earning its keep on the one vote in ten cast
against the comment's majority and fitting lapses beyond that. The Latent Hatred miss list reads refutation 1 post by
post: the two readings disagree evenly, Opus wins where the graph draws white-identity advocacy as supportive edges
the pool weighs at nothing, and the edges win where the crowd labeled hostility toward immigrants and political
opponents as hate against its own code.
