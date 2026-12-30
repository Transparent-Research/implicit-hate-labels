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
3. **The per-edge explanation does not predict.** The decomposition in section 3 is an identity of the sum, not a
   finding. If pairs of comments whose graphs differ by one edge do not show the vote differences the per-edge
   terms predict (NEXT.md item 4b), the terms are bookkeeping and the explanation is false even though the
   likelihood is good.
4. **The fine-tuned text model, as the residual, leaves the edges nothing.** The backbone fine-tuned on the votes
   alone reaches 0.362 nats, 0.004 from the joint model with Opus's edges and a frozen text residual (0.358;
   [graph-heads.md](graph-heads.md)). If the edges add nothing beside the fine-tuned residual (item 1), the graph
   is one reading of the text among others rather than the reading the judges act on; the claim would survive as a
   representation and lose its hold on the verdict.
5. **The weights' variance between readers is below the graph's own noise.** The axis moves an edge's factor by
   about ten percent between the ideology extremes; two drawings of one text differ on 3.3 features. If
   reader-to-reader differences in the weights are smaller than drawing-to-drawing differences in the graph, the
   reader side cannot be separated from the drawer's noise, and the invariance is unfalsifiable at this scale.
   Not yet measured; the sampler extended to the edge weights (item 4a) gives the intervals it needs.

## The worked figure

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
| Against | Opus told who the judge is predicts Latent Hatred's crowd at 0.857 AUC with no labels, above its graph read by a crowd-fitted query (0.836) and its own verdict (0.810) | refutation 1: a reader who knows the judge may draw differently, or the query reads too little; untested with the full edge reading | final-assessment.md |
| Against | What raters of one comment share beyond the graph is large: a latent correlation of 0.6 between two raters of one comment on the probit scale (sigma 1.24 to 1.28 in the type model); the comment effect is worth 0.018 nats on MHS and 0.035 on D3CODE, and the text residual 0.032 | the graph is far from complete; the invariant part of the text is bigger than the graph | lh-type-pool.md; joint-rater-edges.md s1; joint-d3code.md s1 |
| Against | The fine-tuned backbone alone, no graph: 0.362 nats, 0.004 from the joint model with Opus's edges (0.358); the word-graph parser with no Opus call 0.361 | refutation 4, untested: the edges may add nothing beside a fine-tuned residual | graph-heads.md; word-graph.md |
| Against | D3CODE's regions show a sensitivity to comments about Muslims that the axis misses by eleven points | refutation 2 in small: one reader dimension the axis cannot hold | joint-d3code.md s4 |
| Against | The axis moves an edge's factor by about ten percent between ideology extremes; the drawer's own repeat disagreement is 3.3 of 45 features | refutation 5, unmeasured: the reader side may sit under the graph's noise | joint-rater-edges.md s3; pilot-floor.md |
| Neutral | Threshold types against edge-weight types: 0.001 to 0.003 nats apart; a threshold is worth 0.021 nats on MHS and 0.098 on D3CODE, the axis 0.002 to 0.006 | judges differ mostly in degree; the claim allows that but did not predict the proportion | rater-types.md; joint-rater-edges.md s2; joint-d3code.md s2 |

## Reading

1. **The claim is consistent with everything fitted so far, and one number stands against it.** Every result on
   two corpora with per-rater labels fits the factorization: the pool's reading is in continuous weights on the
   edges, the judge is a threshold and an axis, and the weights are the pool's and do not travel while the graph
   does. The number against it is Opus predicting a crowd it was told about better than its own graph read by a
   query fitted on that crowd. The claim says that gap must close when the graph is read in full, through the edge
   model rather than 45 columns; if it does not, something a judge-aware reader does is not a weight on the one
   graph.
2. **The transfer failures are the claim's successes, and have to be reported as such.** The repository has twice
   recorded that the richer the learned weights, the worse they predict another corpus. Under the claim this is the
   expected behavior of a judge's parameters applied to another judge; the graph itself was carried to D3CODE and
   Latent Hatred without being re-drawn, and fitted anew it led on D3CODE. The number to watch is not whether
   weights carry but whether the graph does, and that is measured by refitting, not by transfer.
3. **Within a pool the judge is small, and that is a statement about these pools' depth.** A threshold and one axis
   at twelve to twenty-four ratings per rater may be all the data can show. Wikipedia Talk, at a median of 428
   ratings per worker, is where more dimensions would appear if they exist, and where a worker's axis can be
   carried from one question (toxicity) to another (attack, aggression) inside one pool rather than between pools.
4. **The explanation is exact and untested.** The figure's decomposition is an identity of the model; it becomes a
   finding only if the per-edge terms predict what happens when one edge changes. The observational
   counterfactuals come before any interventional ones, because they need no new labels and because an
   interventional study designed on a decomposition that fails observationally would cost a panel for nothing.

## What comes next

In the order of NEXT.md's "One graph, many readers": the tests of the explanation (intervals on the edge weights,
observational then interventional counterfactuals); the fine-tuned backbone as the joint model's residual, with the
five saved control models; Wikipedia Talk for the depth per rater and the cross-question test; a rater term per
target group on D3CODE. The first refutation's direct test, the joint model's full edge reading of Latent Hatred's
crowd on the final-assessment split against Opus told who the judge is, is added to item 1.
