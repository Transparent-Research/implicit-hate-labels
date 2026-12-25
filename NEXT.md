# After the planned experiments

Directions to try once experiments 1 to 3 are done. Not started.

## Routed review with data-quality-pipeline (preferred)

Use the loop from `data-quality-pipeline` (the `dqp` crate and CLI) on these labels:

1. Calibrate the classifier's loss and confidence against human labels, by stratum (answer x
   confidence, and focus group).
2. Rank cases by how much a review is worth: high calibrated loss, predicted rater disagreement
   (experiment 1's split probability), and disagreement between the classifier and its labels.
3. A frontier model (Opus 5.5) reviews the most valuable cases; a person reviews the special cases
   (refusals, the model and the classifier confidently opposed, and focus-group cases where the
   rater pool itself splits).
4. Report the result as dqp does: a seeded stratified draw with inclusion probabilities, and any
   reference that contains a model reported as agreement, never accuracy.

Experiment 1 bears on step 2. A comment's split is partly the comment and partly who rated it, so a
review queue should rank by the text-driven part (the severity-adjusted models in `exp1b_severity.py`).

## Latent Hatred through a mixture of reviewer types (2026-12-21)

Latent Hatred has no rater identities, only a majority label per post, but MHS gives us rater types: the mixture
fitted in experiment 3 (`ihl.judge_mixture`, PR #3) puts each MHS rater in a type with its own query over the graph,
P_t(yes | graph). The idea: treat each Latent Hatred label as a vote from an unknown mixture of those types, estimate
the type proportions pi_t of the Latent Hatred annotator pool from the training split (maximize the likelihood of the
majority labels under sum over t of pi_t P_t(yes | graph), with a Latent Hatred threshold since "implicit hate" is not MHS's
"hate speech"), then predict a test post's label as sum over t of pi_t P_t(yes | graph_i). Compare with the direct crowd query
fitted on Latent Hatred (report/graph-vs-text.md): if the mixture matches or beats it with far fewer free
parameters, the MHS types transfer across corpora and the Latent Hatred crowd's leanings are readable from its labels.

This is aleatoric in a different sense from experiment 1's heads: there the irreducible spread is over raters of a
comment; here it is over which type the unseen annotator was, a probability we can never resolve for a given label.
The two could meet: a beta-binomial or probit split head whose spread is explained by the type mixture. Needs the
routed MHS rounds first (types are identified by many raters per comment, and the type mixture rests on the 300
drawn raters today) and graphs on a Latent Hatred train split, which the routed Latent Hatred rounds supply.

Both are now in hand (2026-12-23): the routed MHS rounds gave K=3 edge-weight types over 7,912 raters
(report/rater-types.md; W, b and pi by feature name in results/exp3/judge_clusters_mhs_v8_all_all_comment.json),
and every Latent Hatred post is graphed.

What it predicts and what it cannot. As written it predicts the centroid, pbar_i = sum_t pi_t P_t(yes | g_i). The
per-comment distribution is the hard part: a mixture of Bernoullis is a Bernoulli. If each Latent Hatred worker is an
independent draw from the type pool, the three votes on a post are iid Bernoulli(pbar_i), so the spread between
types on a post leaves no trace in its label, and would leave none in the three votes either, since no worker IDs
link posts. On Latent Hatred only pbar can be scored; the per-type profile is the model's claim, carried from MHS.
And pi is identified only through how pbar varies with the graph across posts, which trades off against the Latent
Hatred threshold: the types' thresholds differ (-2.20, -1.91, -1.17), so more of the readiest type and a lower
threshold look alike. Additions before building it:

1. A recovery test on MHS first (experiments/type_recovery.py). Reduce MHS to one majority-of-three label per
   comment, drop the rater IDs, fit pi and a threshold shift the Latent Hatred way with types fitted on other
   comments, and check that it recovers the type shares of the raters drawn (the shift should come back near 0,
   the task being the same). A simulated arm draws labels from the type model itself, which separates
   identification from misfit. If it fails on MHS it cannot work on Latent Hatred.
2. The likelihood link. The released class is a majority of three workers, so under independent workers
   P(label = 1) = 3 pbar^2 - 2 pbar^3, not pbar (approximately: the vote was three-way and explicit hate is dropped).
3. The per-comment output, named. Each type's P_t(yes | g_i) with its share pi_t, and the between-type variance
   sum_t pi_t (P_t - pbar)^2, read as "which kinds of reader would call this hate". Its evidence is MHS's held-out
   ratings of seen raters, where edge-weight types beat threshold types by 0.001 to 0.003 nats per rating: real but
   thin.
4. Two spreads kept apart. Raters of one post disagreeing more than Bernoulli(pbar) allows needs a comment-level
   latent (experiment 1's beta-binomial or probit split head), testable on MHS comments with many raters, not on
   Latent Hatred.
5. Uncertainty in pi from a finite Latent Hatred train split is epistemic: bootstrap it and report it apart from
   the type spread.

Done the same day (report/lh-type-pool.md; experiments/type_recovery.py, experiments/lh_pool.py, ihl.pool_mixture).
The comment term is large (sigma 1.24 to 1.28 on MHS, raters of one comment correlating 0.6 on the probit scale
beyond the graph) and needed: without it the recovery fit drops the mainstream type altogether. With it, pi is
recovered to about 0.05 per share on simulated labels at Latent Hatred's size, but not from real MHS majorities
(0.44 to 0.48 for the least ready type against 0.20), so a pool's shares cannot be read from majority labels. On
Latent Hatred the type mixture loses 0.05 nats and 0.045 AUC to the crowd's own probit query on the same 13
features: the MHS types do not span Latent Hatred's crowd. Next, if wanted: Latent Hatred's own query as the centroid
(fitted with the majority-of-three link and MHS's sigma), MHS's type offsets around it, pi held at MHS's shares as
an assumption; that keeps the label's accuracy and a per-post type profile, which stays unscored on Latent Hatred.

## Curriculum learning by perplexity

Order or reject training samples by a language model's perplexity (or the classifier's own loss),
easy first or outliers dropped, and compare against training on everything. The risk on hate speech
is that rejection removes exactly the coded, unusual posts the task is about; report recall on
implicit hate by target group before and after.

## Paired estimator into dqp (after the red-team run)

`ihl.paired.paired_rates` is the one text-agnostic piece of experiments/red_team.py: two verdict sets on
the same items (original and variant), weights from a dqp draw, strata for the bootstrap, out come the miss
and flag rates before and after with the paired change and interval. Once the red-team report has fixed its
shape, it belongs in data-quality-pipeline as `dqp pair` beside `draw` and `calibrate`, with the design doc
gaining a robustness stage. The perturbers, the lexicon and the scoring stay in the producer repos.

## Predicted graph in place of the LLM's, redone (2026-12-23)

report/graph-vs-text.md withdrew its predicted-graph reading: the benchmark fed the predictor's confidences as
feature values. With every Latent Hatred post graphed there are no ungraphed test posts left, so the test is now
counterfactual: on each seed's graphed test split, swap the LLM graph for the predictor's (from a model whose
training excluded those posts, e.g. the refit holdout) and score graph-only and the stack both ways. That is the
question the routed loop rests on: how much of the graph's gain survives without the LLM.

## Finalization (2026-12-24)

With both corpora graphed, the modeling and assessment close out. The agenda, with what was decided the same day:

1. **Extend the aleatoric probit to severity and to XGBoost on MHS.** Done as ihl.ordinal (ordered probit over the
   no / unclear / yes item with a comment latent and shared cutpoints; heteroscedastic Gaussian on the IRT
   hate_speech_score) and experiments/mhs_graph_heads.py: every head, linear / one hidden layer / XGBoost, on the 45
   graph features, the 13 compact ones, the embeddings and the stack, on experiment 1's splits and test comments.
   Published reference: Kennedy et al. 2020, RoBERTa-Large fine-tuned, MAE 0.861 / Pearson 0.839 on the score.
2. **Opus asked directly** (experiments/opus_direct.py): the seed-0 Latent Hatred test split (4,079 posts, p_hate and
   a label under the study's decisions) and 2,000 drawn MHS test comments (own answer, expected yes share, 0-10
   severity), on the subscription lane. Compared with the graph query, the fine-tune, the stack and the published
   scores in experiments/final_assessment.py and report/final-assessment.md.
3. **Judge-type inference ("Dirichlet")**: Latent Hatred releases no per-judge votes (one majority class per post;
   stage 2 has a second category label only), so the inference is trained and scored on MHS
   (experiments/judge_inference.py, report/judge-inference.md): reveal a held-out rater's ratings one at a time,
   watch the type posterior sharpen, score their remaining ratings; a Dirichlet posterior over a pool's shares from
   n identifiable raters. Carried to Latent Hatred only as the per-post type profile under MHS's shares
   (report/lh-type-pool.md), which Latent Hatred cannot score.

Added the same day: Opus asked to predict the crowd's verdict instead of giving its own (opus_direct.py
--corpus lh-crowd) reaches AUC 0.857 on the test split, above the crowd-fitted graph query (0.836); the earlier
"graph beats Opus itself" reading was about the referee. Untested: that crowd prediction stacked on the fine-tuned
text model and the graph.

Left after this: a simulation arm for Latent Hatred (three MHS-type judges per post, what the method would recover
if votes were released); the red team's C_aug and the learned normalizer; the predicted-graph counterfactual above.

## Edge weights from text (2026-12-24)

Opus does not score the edges: an edge has a source, a free-text relation, a target and its type, stated or
implied, a deniability level and a valence, and the graph one overall confidence. Weights come from the judge's
query, one per edge type. The question: learn edge weights for text, in fine-tuning or on embeddings, alone
and with the rest. In order of cost: (1) a multi-task fine-tune, crowd-label head plus 45 graph-feature heads on
61,000 graphs and 12,234 labels, scored against the fine-tune and the stack and then red-teamed; (2) the soft
graph in the stack, the predictor's feature probabilities beside the LLM's 0/1 graph, not in place of it;
(3) the relation text embedded and pooled over hostile own-edges as a query input; (4) a v9 prompt asking a 0-100
strength per edge on a 1,000-post sample; (5) a text-to-graph encoder emitting nodes and typed edges, the local
replacement for the LLM in the routed loop. The plan with the public-release tiers is in job-hunt
(plans/transparent-research-public.md).

Done the same day, items 1 to 4 (report/edge-weights.md; experiments/multitask_finetune.py, soft_graph_stack.py,
relation_text.py, graph_strength.py; red_team.py gained the `multitask` system). None of the four moves the
text-plus-graph system's graph: the multi-task head equals the fine-tune on the 60/20/20 split (AUC -0.003) and
beats it by 0.010 AUC and 1.1 macro-F1 on the 80/10/10 splits (its stack 81.9, AmpleHate's 81.9), as easily fooled; the
predictor's soft graph lifts a graph-only query (+0.022 AUC) and adds nothing in the stack, and alone keeps
+0.001 of the LLM graph's +0.025 over text (the predicted-graph counterfactual, measured honestly at last);
relation text adds at most +0.006 to the linear query and nothing to the stack; the LLM's own 0-100 strength
is a recoding of stated against implied and deniability and changes the query by -0.003. The graph's gain is
the LLM's reading, not a weight on it. Item 5, the text-to-graph encoder, stays open.

## A small model for the graph (2026-12-24)

The goal: state of the art on a model that runs on a Lambda CPU, with the graph eventually drawn by a small
model. Six steps, all run 2026-12-24 and 2026-12-25 (report/small-graph-model.md): an Opus-built node inventory
(experiments/node_inventory.py, 637 nodes), a lexicon from the context notes with Opus canonizing each recurring
term (src/ihl/notes.py, experiments/notes_lexicon.py; --augment on the multi-task fine-tune), a 5-way head per
node (--nodes), soft targets from 3,000 re-graphed train posts (--regraph), the router (graph_router.py) and the
dqp audit (graph_audit.py). The small model is at the LLM's self-disagreement on the edges and the form and three
times above it on the ordinal dimensions, which nothing moved; its named edges are a high-precision sketch
(recall 0.16 against the LLM's 0.67); the canonical lexicon is the one transfer that worked, cutting the coded-name
loss to +15.8 from +32.7 at no cost on clean text.

Open: (a) the ordinal dimensions, the whole distance to the floor: a longer context or a larger small model
(the 8B class on CPU is the ceiling for Lambda), or the dimensions as the one thing the LLM fallback is routed
for; (b) the named graph's tail wants span tagging plus inventory lookup, not a head per node; (c) the
canonical lexicon's neutral-substitution loss (+48.5) is the dictionary's blind spot, worth a model that reads the
gloss as evidence rather than as the trigger; (d) a three-seed replication of the lexicon and soft-target fits
before any of the +0.002 to +0.005 label-head differences are read as real.

## Raters and edges modeled jointly (2026-12-25)

Done (report/joint-rater-edges.md; src/ihl/joint.py, experiments/joint_rater_edges.py): continuous edge weights
learned from the MHS ratings jointly with a rater embedding that scales them, MAP fit then Metropolis-within-Gibbs
over the raters, population averages, reweighting by ideology, Latent Hatred transfer and pool characterization.
Best vote model in the repository; one rater axis; demographics place no new rater; weights do not transfer
across questions. The public corpora with per-rater ids are surveyed in report/per-rater-datasets.md.

Open: (a) a second host corpus: Social Bias Frames (closest to Latent Hatred, 307 workers, politics among the
demographics), D3CODE (4,309 raters, moral foundations, 4,554 items) or CREHate, each needing its posts graphed;
(b) Wikipedia Talk Toxicity (median 428 ratings per worker) to test whether more than one rater dimension appears
with more ratings per rater; (c) a posterior over the edge weights themselves, for intervals per edge; (d) a
dedicated vote head, so the hate vote needs no recalibration.

## A comment effect, and D3CODE as a second host (2026-12-25)

Done: the joint model gained a shared draw per comment (ihl.joint, comment_effect), integrated over the comment's
ratings as the booster's probit does; with it the MHS vote model is 0.390 (graph) and 0.358 (+ text), and every
comparison is now reported both ways (votes together, each vote alone). The held-out-rater test gained a
demographics score that keeps the spread of individuals (demographics place MHS raters by 0.002, D3CODE raters by
0.011). D3CODE graphed in full (d3code_graph.py, $88 notional) and fitted (joint_d3code.py, report/joint-d3code.md):
the model holds, the edges add nothing for offensiveness, region reweighting reproduces regional verdicts.

Open: (a) a rater embedding per target group, the sensitivity D3CODE's regions show to comments about Muslims that
one axis misses; (b) Social Bias Frames (44,671 posts to graph) and CREHate (1,580) as further hosts; (c) the
sampler with the comment draw (rater and comment draws alternating). Answered: D3CODE's coarse model reads Latent
Hatred's crowd at 0.805 AUC with no label but adds nothing to the Latent Hatred stack (81.1 against 80.9).

