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


## Relation embeddings and the graph's structure (2026-12-26)

What the models read of the graph today. The Latent Hatred crowd query (probit, XGBoost, the stack) reads the 45
columns of ihl.graph_features: 28 indicators of (target type x carriage) over hostile own edges, their count, and the
dimensions. It never sees the relation phrase, the named target, supportive or neutral edges (25% and 7% of own
edges; on MHS a supportive edge weighs -0.18 to -0.27), how many edges of a type a post has, which edges co-occur
(37% of Latent Hatred posts carry hostile and supportive edges together, the in-group/out-group contrast), the
quoted speakers' edges, or the free text (community_function, rhetorical_frame, speaker notes, context notes). The
MHS joint model (ihl.joint) reads each own edge as tanh(node + relation + carriage/valence/type), the relation a
frozen ModernBERT embedding through PCA-128 and a linear map, and sums the edges' weights independently. No model
learns a weight per edge from Latent Hatred's labels. Relation phrases are nearly all unique (98,628 distinct over
147,898 edges in the three corpora; 60% of edges carry a phrase seen once), so a relation cannot have its own
embedding until the phrases are canonized or encoded.

The architecture. Keep the joint model's read (a sum of per-edge weights, scaled per rater) and replace what goes
into it:

    edge token   e = role(source) + R(relation) + T(target node) + emb(carriage, valence, target type)
    post tokens  = edge tokens + dimension tokens (+ community_function / rhetorical_frame as a separate arm)
    context      h~_e = a two-layer transformer over the post's tokens, attention biased for edges sharing a node
    read         u_ij = sum_e w(h~_e) * exp(z_j . M h~_e) + a . pooled + b_j

- R: a canonical relation inventory built by Opus on the subscription lane, as the node inventory was: families and
  a few hundred relations per valence, every phrase mapped; a learned embedding per relation (family plus relation,
  initialized from the encoder's embedding of its name and gloss), plus a residual from the phrase's own embedding
  (frozen, or a fine-tuned phrase encoder), shrunk toward the canonical one.
- Relation x target: a low-rank bilinear term r_e^T D t_e beside the additive one, so a relation's weight can depend
  on whom it targets (within a node the MHS weights vary almost as much as between nodes, sd 0.16 against 0.19).
- Context: attention over a post's edges with the read still additive per edge, so each edge keeps a weight that
  now depends on its neighbours (the in-group/out-group contrast; the author against a quoted speaker).

Training signal. MHS ratings through the joint read; Latent Hatred crowd labels through a probit read, with the
stage-2 implicit category as an auxiliary head; Latent Hatred stage 3's 12,036 human-written (target, implied
statement) pairs, unused so far, as a contrastive target for the edge embeddings and as a human reference for the
LLM's edges; the 3,000 re-graphed posts as positive pairs (invariance to the LLM's own variation); masked-relation
prediction over every graph. One shared encoder with a read per judge (MHS, D3CODE, the Latent Hatred crowd) tests
whether the embedding carries where the weights did not.

Experiments, in order:

0. The histogram's losses: supportive and neutral edge indicators, edge counts by type and the most frequent target
   nodes added to the 45 columns; Latent Hatred graph-only and stacked on the 80/10/10 protocol.
1. An edge-set model on Latent Hatred's labels: joint.py's edge encoder with no raters, a probit fitted on the
   crowd, against the 45-column probit and XGBoost, alone and stacked.
2. The relation inventory (lane: propose, map, extend from "other", remap), then canonical relations and the
   bilinear term on the MHS joint harness against the relation PCA (the bar: the 0.027 to 0.048 nats the per-edge
   weight already gives).
3. Contextualized against independent edge weights, on MHS and Latent Hatred.
4. Pretraining (stage-3 alignment, re-graph pairs, masked relations), then label curves on Latent Hatred: the frozen
   encoder with a linear read at 500, 2,000 and every label against the 45 columns; and the shared encoder across
   judges.

Expectations: beside the fine-tuned text model the 45 columns have held most of what the crowd's verdict needs
(relation text and soft graphs added nothing to the stack), so the gains to look for are graph-only models,
per-rater votes on MHS, label efficiency and transfer across judges more than the Latent Hatred stack.

In progress (report/relation-embeddings.md; experiments/relation_inventory.py, histogram_losses.py, edge_data.py,
edge_set_lh.py, relation_joint.py, edge_pretrain.py; src/ihl/edgeset.py). Done 2026-12-26: the relation inventory
(propose, map, extend, remap, recheck: 439 relations in 56 families, 0.4 to 0.6% of each corpus's edges left in
"other", 81% self-agreement on the relation and 86% on the family), experiment 0
(everything the 45 columns drop: graph-only XGBoost +0.011 AUC, the stack +0.002), and the MHS arms without canonical
relations (the phrase carries the edge weight, the node adds 0.002 beside it; a sentence-embedding phrase encoder
-0.005 nats, context -0.004, quoted speakers' edges -0.002). Done 2026-12-27: the canonical-relation arms on MHS and
D3CODE (nothing beside the phrase; the relation x target term costs 0.004), the Latent Hatred edge-set suite (no
better than XGBoost on the 45 columns), the canonical arm of experiment 0 (+0.007 AUC for XGBoost). Not run:
experiment 4; the word-to-graph parser below takes up its question.

Open: the target nodes are not canonized as completely as the relations. The 637-node inventory places 70% of Latent
Hatred's edges, 65% of MHS's, 61% of D3CODE's and 54% of the re-graphs'; the rest (42,366 distinct target strings)
never went through a map pass and fall to other:<target type>: individuals a third of them (stephen harper, david
duke, roy moore), abstract ideas a quarter (white genocide, national socialism, religious freedom), generic
pronoun targets ("unspecified 'they'"). A map pass over them against the node inventory, with an extend step for
the frequent leftovers, in relation_inventory.py's pattern, would let the node embedding and the relation x target
term see them.

## Word-to-graph parser with a reviewer query (2026-12-27)

Why. The relation-embeddings arms ended within 0.005 nats of the joint model as reported: the edge
representation is not where the remaining loss is. The graph and the text meet only in a late sum (the text
residual, frozen mean-pooled ModernBERT-large, is worth 0.032 nats per vote on MHS, more than anything done to
the edges). The redesign moves the graph into the token representations: the model reads the words, builds the
graph from them (some words are topics, some are relations), and each reviewer reads that graph through a query.

What the labels are (measured 2026-12-27, the three corpora's graphs of record):

- An edge's source is the author 96.5% of the time (the rest: sharers, retweeted accounts, quoted public figures).
  The author is the vantage point, not an entity; the entities are the topics, mostly groups.
- Topics per post: 2.16 Latent Hatred, 2.04 MHS, 2.32 D3CODE; two or more topics in 73 / 66 / 79% of posts, two or
  more groups in 39 / 27 / 34%, hostile and supportive edges together in 37 / 23 / 35%. Own targets: protected
  groups 34%, individuals 27%, abstract ideas 13%, political groups 10%, institutions 9%.
- The schema stores author-to-topic stance edges. A relation between topics ("immigrants are replacing white
  people") is flattened into two stance edges or folded into a phrase ("casts as replacing"); explicit
  topic-to-topic edges are essentially absent.
- Words: on Latent Hatred's own edges (stemmed, generic verbs such as "casts as" dropped) the target shares a word
  with the post for 64% (stated 70%, implied 54%), the relation phrase shares a content word for 38% (43%, 31%),
  both for 25%. A lower bound: Opus paraphrases ("casts as violent" from "thugs").

Architecture:

```
words -> encoder -> token states, plus one implied-topic slot per target type
  per position: topic gate and a link into the node memory (637 nodes + other:<type>);
                relation gate and a relation embedding in the e5 phrase space (open-ended),
                valence, carriage; an arc to the position of the topic it is said of
  -> a soft graph: relation positions, each with its topic (a word or an implied slot)
  -> the reviewer query: u_ij = sum_i gate_i * w(h_i) * exp(z_j . M h_i) + b_j  (+ the comment's shared draw)
  -> an ordered probit per survey item (ihl.joint)
```

Training: vote NLL + lambda x graph loss. The graph loss is weak alignment, with no word-level labels:

- node presence by noisy-OR over positions, against the post's Opus target nodes (some word, or an implied slot,
  must refer to each);
- each Opus edge's likelihood marginalized over the position that carries it: its relation phrase (against the
  batch's phrases), valence, carriage, and an arc to a position linked to its node. Lexical matches of the target
  and the relation enter as a prior on the alignment.

v1 (frozen backbone, MHS): ModernBERT-large token states frozen (the backbone of the text residual), two trainable
layers, the heads above, trained and evaluated inside ihl.joint with the parser in place of the edge encoder.
Word-only: no Opus feature at test time (the graph features zeroed, a global comment effect). Arms, five seeds,
paired over test comments:

- text baseline: rater scalar + the mean-pooled text residual, word-only;
- the parser with lambda = 0 (the architecture without the graph);
- the parser with lambda > 0 (graph supervision), and with d_z = 4 (a wider reviewer query);
- reference: the joint model with Opus's graph at test time (0.390 graph only, 0.358 with the text residual).

Questions: does graph supervision improve word-only vote prediction (lambda > 0 against 0)? How close does
word-only come to Opus's graph? Diagnostics: node-set recall and precision against Opus on test comments, the
aligned position's relation retrieval, the share of edges aligned to implied slots, attention per reviewer.

v1 results (2026-12-27, report/word-graph.md): graph supervision helps the word-only model, most at lambda 0.1.
Vote NLL, five seeds: text 0.3744, parser without the graph 0.3708, lambda 0.1 0.3611, 0.3 0.3643, 1 0.3693;
Opus's graph at test time with the text residual 0.3582. Lambda 0.1 is 0.0133 below the text baseline (every seed)
and 0.0097 below the same parser without the graph, 0.0029 above the model that reads Opus's graph.

Grammar arms (running; experiments/word_graph.py, ihl.wordstruct), lambda 0.1, over words (frozen token states
mean-pooled per word), five seeds against v1 and a word-level v1 control (words_l01):

1. tree_l01: a labeled non-projective dependency tree over the words, marginals by the matrix-tree theorem; a
   relation word's topic is a word directly attached to it under the "of" label; one structured-attention step
   reads each word's expected parent and children.
2. chart_l01: a CYK chart with a small grammar (T topic, R relation, P predication, C compound, S stance, O other;
   P -> R T | T R | P T | ..., C -> P P | ...); a word's topic and relation gates are its preterminal marginals,
   a relation word's topic a topic word in the same predication; one structured-attention step reads the words
   that share a predication.

`word_graph.py show --config <arm>` prints the best tree or chart on eight test comments next to Opus's edges.

3. After the network labels: UBL-style lexicon induction (Kwiatkowski et al. 2010) as a teacher. The labels tie
   topics, predicates and modifiers to words; the lexicon pairs words with a category (T, R, S) and a meaning (a
   node, a relation), and the tree and chart arms train against derivations instead of bare graphs.

Red team, after the grammar arms: AmpleHate (Lee, Hahn, Ahn and Han, EMNLP 2025) trained here, first as a
reproduction check, then as a fifth system in experiments/red_team.py. The code is public
(github.com/leeyejin1231/AmpleHate, MIT, commit 7280e0e); no weights are released. The released code against the
paper (read 2026-12-27):

- Post set: the paper's IHC is ImpCon's refined set (18,666 posts: implicit-hate posts with stage-2 and stage-3
  annotations, and not-hate posts) at 14,932 / 1,867 / 1,867. Our 80/10/10 splits cut all 20,391 implicit and
  not-hate posts, so report/graph-vs-text.md and the README's "on this protocol" rows put AmpleHate on a different
  post set. The split files are not released; ImpCon's prepare_ihc_pure.py shuffle (random_state 42, which it cuts
  60/20/20) cut at 80/90 gives the paper's sizes.
- Threshold: tuned on validation (0.05 to 0.95, the best positive-class F1); our protocol is macro-F1 at 0.5.
- Metric: the paper reports macro-F1; the released test.py computes weighted F1 (train.py's validation uses macro).
- NER runs only in training: the validation and test loaders set use_ner=False, so every test post's target is
  [CLS] and the target attention reads [CLS] alone.
- The target attention softmaxes over the batch (Q (B, d) times K^T (d, B)): a post's score depends on the other
  15 posts in its batch, in training and at test.
- The NER taggers are CoNLL-03 (PER, ORG, LOC, MISC). Of the kept labels {ORG, NORP, GPE, LOC, EVENT} only ORG and
  LOC exist; group names ("Muslims", "Jews") are MISC. Entities are matched as whole strings against the uncased
  word pieces, so a capitalized or multi-piece name cannot match. Measured on the refined train split
  (results/exp7/amplehate_coverage_ihc_refined.json): the large tagger matches a target in 376 of 14,932 posts
  (2.5%; 1,646 have an ORG or LOC, and 2,953 MISC entities are dropped); the base tagger's hub config names its
  labels LABEL_0 to LABEL_8, so it keeps none.

1. Reproduction (experiments/amplehate.py: the released code fetched at that commit and driven through its own
   train and test functions, unmodified): the refined 80/10/10 split, bert-base-uncased, both NER taggers, lambda
   in {0.5, ..., 1.5} picked on validation, 6 epochs (the paper; the released config says 4), three seeds. Macro-F1
   and weighted F1 at the tuned threshold and macro-F1 at 0.5, against the published 81.46 and 81.94; NER coverage
   (training posts with a matched target); how far test scores move between batches of 16 and batches of 1.
   Large tagger done 2026-12-28 (report/amplehate.md): 78.5 macro-F1 and 82.2 weighted F1 (published 81.94), the
   lambda 0 control 78.7 and 82.1; 3 to 4% of test labels flip between batch 16 and batch 1. Base tagger (no
   targets) 2026-12-29: 79.0 macro-F1, 82.5 weighted against the published 81.46, 5 to 11% of test labels flip.
2. AmpleHate as described: attention per post over its own targets, NER at test, entities aligned to word pieces
   by character offsets, MISC kept. Same protocol.
3. One protocol for the comparison: both versions on our 80/10/10 splits (macro-F1 at 0.5 and tuned), and our
   fine-tune and stack on the refined split, then the README and report rows corrected.
4. Red team: trained on a split that holds out the drawn red-team posts (as graph_pred's rt_seed0), scored raw and
   behind the normalizer on every attack set, adaptive attacks picked against it. The design predicts that attacks
   hiding the group name (coded names, character attacks on group names, pronouns for names, the group-dropping
   attack) cost the described version more than the plain fine-tune, if its targets carry weight; the released
   version never runs NER at test, so they should cost it what they cost a fine-tuned BERT.

After v1: fine-tune the encoder's top layers; a reviewer-type mixture prior (K reviewer-type queries plus a small
per-rater offset: MHS raters have about 17 ratings each, a free query per rater overfits, and more rater dimensions
have added nothing so far); typed arcs between topic positions (the topic-to-topic DAG), latent at first, then
supervised by the pilot's topic relations if they hold up; every label source as a reviewer in one utility space
(MHS and D3CODE raters, Latent Hatred's crowd, Opus's dimensions as heads); layer-wise probes of ModernBERT and e5
for the graph's parts.

Lane (approved; started the evening of 2026-12-27):

1. Target map pass: the 42,366 target strings never placed on a node, against the 637-node inventory, with an
   extend step for the frequent leftovers (about $40 notional). Supplies the node memory's labels. Done 2026-12-27
   ($48; report/word-graph.md): 950 nodes, 79 to 87% of each corpus's edges on a named node, from 54 to 70%.
2. Network-labels pilot (experiments/network_labels.py; replaces the word-marking pilot). Done 2026-12-27
   (report/word-graph.md): $17 per 1,000 posts; the earlier edges steer the labeling (topic agreement 0.91 given,
   0.80 blind). Each post as a network:
   topics (with every word that refers to each, the author's in-group among them), predicates between two topics
   or of one (with the words that express each and the words that hedge or ironize it, carriage, deniability,
   device), the author's stance toward each topic derived from the predicates, and voice. The old graph is the
   stance layer. 1,000 posts (500 Latent Hatred, 500 MHS) with their earlier edges given (each stance lists the
   edges it accounts for); the first 100 of each corpus again for self-agreement and again without the earlier
   edges for what they steer: 1,400 items, 140 calls (roughly $20 notional, about twice the marks' output per
   post). Measures how much of the network is in the words, how often posts relate two topics, agreement, and
   decides whether to relabel all 65k posts this way.
3. Network labels for all of MHS (approved 2026-12-28; started that night): 39,565 comments with their earlier
   edges given (the pilot showed the given labeling is the steadier one, topic agreement 0.91 against 0.80, and
   it keeps the old graph as the stance layer), in a seeded random order, the pilot's 500 reused; then 2,000 of
   them blind in their own calls, to measure how far the edges steer at scale. 4,107 calls, about $700 notional,
   about 11 hours (`network_labels.py label --domain mhs`, `check --run mhs`). MHS first because the grammar arms
   train on it: the words of topics, predicates and modifiers supervise the next round's preterminals and close
   the implied-slot escape hatch. Latent Hatred and D3CODE after, if the round shows the labels help.

## Graph heads inside the encoder (2026-12-28)

Why. The grammar arms (report/word-graph.md) showed where the word-to-graph parser is limited: its graph loss is a
weak alignment, so under a grammar the cheapest fit leaves the words unparsed and routes the graph through the
implied slots; the tree's gain over the word control looks like its normalization, not a syntax; and the parser
reads frozen token states through two layers, meeting the backbone only at its output. The network labels change
the first limit: every topic, predicate and modifier now comes with the words that carry it (spans verbatim
99.99%; all of MHS, Latent Hatred next), so the graph can be supervised per token and per token pair instead of
aligned per post. The design below moves that supervision inside the encoder.

What the labels give, per post (data/exp2/network_labels_<domain>/<id>.json):

- topics: a name, a type, a node of the 950-node inventory (or other:<type>), implied or not, and their words
  (9% of topics have none);
- predicates: a relation phrase, one or two argument topics (30% binary), their words (stated ones always, implied
  ones 80%), their modifier words (hedges, irony), carriage, deniability, device;
- stance: the author's valence toward each topic, derived from the predicates, with the old edges it accounts for;
- voice: own, reporting, quoting (93% own on MHS).

Supervision targets: a tag per token (topic k / predicate k / modifier of predicate k / other), a node per topic
span, arcs predicate -> argument topic and modifier -> predicate (and topic -> topic through a binary predicate),
the predicate's relation phrase (in the e5 space, against the batch's phrases), valence, carriage, deniability,
device. The noise floor is the pilot's repeat with the edges given: topic F1 0.89, valence 0.99, binary predicate
F1 0.70, words Jaccard 0.81. The 2,000 blind labelings are a second test of the same heads, and of how much the
given-edge labels inherit from the old graph.

Architecture:

    backbone      ModernBERT-large (28 layers; the text residual's backbone) or BERT-large (24; AmpleHate's class),
                  the top k layers trainable (full or LoRA), the rest frozen; one implied slot per target type
                  appended, for topics with no words only
    graph head    shared across the supervised layers l in S (e.g. 16, 20, 24, 28), reading the layer's token states:
      tags        per token: topic / predicate / modifier / other, B/I for spans (softmax; a CRF if spans fragment)
      link        topic span, mean-pooled -> node memory (950 nodes + other:<type>)
      arcs        biaffine over token pairs: predicate -> argument, modifier -> predicate, topic -> topic
      attributes  per predicate span: relation embedding (e5), valence, carriage / deniability, device
    attention     at the supervised layers, one or two heads' attention rows from predicate tokens are trained toward
                  their argument tokens (Strubell et al. 2018, LISA): the attention matrix is the arc matrix, no new
                  parameters; a second variant feeds all heads' attention logits for a token pair to a small MLP
                  that outputs the arc type (the "MLP over the KV matrix")
    deep          the graph loss at every layer in S, weighted toward the top; the per-layer scores say where in
                  the network the graph forms, and whether the later layers can use it
    read          ihl.joint: the edges are the predicate spans gated by their tag marginal, each with its argument's
                  state through the arc; u_ij = sum_e gate_e w(h_e) exp(z_j . M h_e) + b_j, the comment effect as
                  before; every judge in one utility space (MHS raters, D3CODE raters, Latent Hatred's crowd through
                  a probit on the pooled read)

Training: vote NLL + lambda x graph loss (tags CE, link CE, arcs per predicate softmax over tokens, attributes CE,
relation InfoNCE against the batch's phrases), the graph heads warmed up on the labels first. The GB10 (128 GB
unified) fits a full fine-tune of ModernBERT-large on 39,565 comments of about 60 tokens in minutes per epoch.

Arms, five seeds, paired over test comments, MHS 70/10/20 as before:

0. Controls: the same trainable layers without the graph loss; v1 (0.3611), the tree (0.3587), Opus's graph at
   test time (0.3582).
1. Supervised tags and arcs at the top layer only, backbone frozen, two adapter layers: the v1 setting with the
   weak alignment replaced by the labels. Isolates what word-level supervision is worth.
2. The same with the top k layers trainable.
3. Deep supervision at the layers in S; attention supervision; the MLP over heads. Layer-wise tag and arc F1.
4. The CYK chart with supervised spans: P is the smallest span covering a predicate's words and its arguments,
   the preterminals come from the tags. Tests whether a grammar helps once the words are pinned, which the
   grammar arms could not test.
5. Latent Hatred: the encoder with a crowd probit on the 80/10/10 protocol (macro-F1 against the stack's 81.9 and
   AmpleHate), its labels once the lane has them; then the red team.

Scores: vote NLL; tag, arc and node F1 against the labels and against their noise floor; the blind labels; the
per-layer curves; Latent Hatred macro-F1; red-team miss rates.

Order (2026-12-28, report/encoder-probes.md): the frozen probes first (experiments/encoder_probes.py), then the
panel B ceiling (experiments/encoder_ceiling.py), then the heads. Done so far, seed 0: the probes peak at layers 15 to
19 (tags 0.77 / 0.73 / 0.52, biaffine arcs 0.76 on arguments, the attention MLP 0.72, the best untrained head 0.48,
nodes 0.75 at every layer) and fall to the final norm; the ceiling is flat (gold rows at layer 16 head 7 in training
and at test +0.002 [+0.001, +0.004] against the control over three seeds, the same as uniform rows; the
gold-trained model needs no gold at test). So: the biaffine head is the arc head, the attention variant is dropped, the supervised layers S are
15 to 19 and the top, and the fine-tuned backbone (0.3640 over five seeds: 0.010 below the frozen text residual, 0.003
above the parser, 0.006 above Opus's graph; its recipe untuned, best epochs 1 to 4) is the control the graph heads
must beat. Next: arms 1 to 3 as biaffine + token heads on the fine-tuned backbone, after a steadier fine-tuning
schedule for the control. Risks: the predicate words are sparse (two or three
per predicate), so the tags are imbalanced; implied topics keep a slot, which must stay closed to topics with words;
attention supervision can cost the language model (LISA found one head at one layer harmless; more is a test);
the given-edge labels carry the old graph's stance, so a gain over Opus's graph must also show on the blind labels.

Done (2026-12-29, report/graph-heads.md): the heads on the fine-tuned backbone (experiments/graph_heads.py,
graph_heads_lh.py), the text-to-graph encoder and its transfer (graph_export.py), the family check (relation_space.py).
The control on a steadier schedule 0.3620 over five seeds (level with the word-graph parser, 0.004 above Opus's
graph); the labels as an auxiliary loss cost the votes in proportion to their weight (level at lambda 0.1, +0.001
at 0.3, +0.004 at 1, the heads learning the graph the same at each); the read arms not run (the fit hung in read1's first
seed and was stopped, the GPU released until the labels, the architecture or the loss show more promise).
On Latent Hatred +1.3 macro-F1 over the same recipe (one control seed of three carries it), level with the text fine-tune, 2.4 below the Opus-graph stack.
The soft graph transfers to White (+6.1 macro-F1 over the frozen embedding alone, +1.5 in a stack with the
fine-tune, its interval reaching zero, level with AmpleHate there) and not to D3CODE's offensiveness ratings. The relation space recovers the
canonical families untold. What this says: the labels are worth most where no LLM graph exists at test time and the
text model is weak (White), least where a rater model already reads the backbone's states (MHS). Next: the MHS arms at
lambda 0.1 and 0.3 and the read arms; then the soft graph as the joint rater model's edges on MHS and D3CODE (the
export model's edges in place of Opus's, the test of the design's promise at test time without an LLM call); then
SBIC capture and label (the human implied statements as predicate labels).

## Datasets to capture, and when to label them (2026-12-28)

Why. AmpleHate's table covers seven corpora (IHC, SBIC, DYNA, HatEval, ToxiGen, White, Ethos); every number here
is on IHC alone, and the White column (75.17 against BERT's 44.78) is being rerun (report/amplehate.md, "White").
Several of those corpora fix the speaker or the target by construction, so a classifier trained on one learns a
prior about who is talking and about whom rather than a reading of the text. The graph separates the two: who
speaks and about whom are nodes, the relation is the edge. A corpus that fixes a node is a test of the rest of
the graph, and of whether a text model's number on it is the prior.

What each corpus fixes, and what it offers the graph heads (NEXT.md, "Graph heads inside the encoder"):

| Corpus | Items | Fixed by construction | Own annotation that maps to the graph | Access |
|---|---|---|---|---|
| Latent Hatred (IHC), in use | 21,480 | speaker population: hate-group accounts and their followers | target and implied statement for implicit posts (stage 3) | survey-gated; have it |
| Measuring Hate Speech, in use | 39,565 | nothing; three platforms | ten ordinal items per rater, target groups | CC BY 4.0; labeled |
| D3CODE, in use | 4,554 | nothing | per-rater offensiveness | CC BY 4.0; graphed |
| Social Bias Frames (SBIC) | 44,671 | nothing; Reddit, Twitter, Gab, Stormfront with the source kept | implied statement (free text), target group, intent, in-group speaker, per-worker ids and demographics | CC BY 4.0, Hugging Face allenai/social_bias_frames; 17,501 / 16,738 / 112,900 worker-post rows |
| DynaHate (DYNA) | 41,144 | the speaker is an annotator writing to beat a model | type (derogation, animosity, dehumanization, threat, support), target, original-perturbation pairs by id, round | CC BY 4.0, GitHub |
| White (de Gibert 2018) | 10,944 sentences | speaker population: Stormfront; user id and subforum kept | how much context the annotator needed per sentence (num_contexts; 9% needed some) | CC BY-SA 3.0; cloned, data/white/raw |
| Ethos | 998 binary, 433 multi-label | nothing; YouTube and Reddit | violence, directed against generalized, eight target categories | GPL-3.0, GitHub |
| HatEval (SemEval 2019 Task 5) | 13,000 English | target: immigrants and women; the test set is a known shift from train | target type (individual or group), aggressiveness | request form to the organizers |
| ToxiGen | 274k generated, 9,900 annotated | speaker: a prompted model; target: one of 13 groups, a generation parameter | prompted intent, per-rater harm for the annotated set | Hugging Face, agreement; license unstated on the card |

Principle: capture now, label later. Capturing a corpus is fetching it, building a split, and running the
text baselines on it (the fine-tuned encoder, AmpleHate from its released code with the lambda 0 control), which
costs GPU hours and no labels. Labeling a corpus is the network-label lane (about $0.02 a post notional at the
MHS rate, $747 for 39,565), and its schema, topics and predicates with their words, stance, voice, is what the
graph heads are supervised on. A schema change after labeling is a relabel, so no corpus is labeled until the
graph heads design is fixed and the MHS round has shown the labels help (the gate already set for Latent Hatred
and D3CODE under "Network labels"). Two schema questions the capture should settle first:

- Whether the labeler is told the source. A Stormfront sentence read blind and read as Stormfront can get
  different speakers and stances; the AmpleHate README's White example ("The German men sound so sexy") is hate
  only under the forum's reading. A pilot of a few hundred White sentences, labeled blind and with the source,
  measures how much the speaker prior moves the graph. If it moves it, the source becomes a given context node in
  the schema (as the edges were given in the MHS round), never something the heads must infer from the text.
- Whether the human implied statement in SBIC and Latent Hatred's stage 3 can serve as a predicate label
  directly, so that part of the supervision is human rather than Opus's. The relation head is trained against
  phrases in the e5 space, so the free text fits as it is; the question is coverage (SBIC gives a statement only
  for offensive posts) and agreement with the network labels on an overlap.

Order:

1. White: AmpleHate lambda 1.0 and the control on white_full, done 2026-12-28 (report/amplehate.md, "White"): the
   control 77.7 macro-F1, AmpleHate 78.1, the published baselines at the all-noHate floor; on the authors' balanced
   sample the control 81.8 and AmpleHate 81.0.
   Next our encoder on the same splits, and held out by user and by subforum, which the metadata allows and which
   tests whether the speaker carries the number.
2. SBIC: fetch, the published split, the encoder and AmpleHate baselines; its SBIC column (84.03, within 0.3 of
   BERT) is the one AmpleHate did not win. The per-worker rows go to the joint rater model as the third host
   (report/per-rater-datasets.md). First corpus to label once the gate opens: the implied statements are the
   human check on our predicates, and the kept source lets the source-context question be measured on Reddit,
   Gab and Stormfront within one corpus.
3. DynaHate: fetch, its split, the baselines. Its perturbation pairs are a red-team set made by hand (the same
   content flipped between hate and not hate); the type field maps to carriage and device. Label its test split
   and the pairs only, after SBIC.
4. Ethos: fetch; test-only. Too small to train; its violence, directed and target fields check the graph heads'
   attribute predictions zero-shot.
5. HatEval and ToxiGen: test-only if at all. Both fix the target; ToxiGen's speaker is a prompt, so it never
   trains the graph. HatEval needs the organizers' form.

Scores for the capture: per corpus, the encoder and the AmpleHate control against the published column, so the
seven-column table has our numbers beside it; per corpus, the drop when training and testing cross corpora
(train on MHS or Latent Hatred, test on each), which is the measure of how much of a within-corpus number is the
corpus's prior. The speaker-fixed corpora (White, Latent Hatred, ToxiGen) are reported as a group, since on them
the graph's speaker node is a constant and only the target and relation are being read.

## One graph, many readers: the joint model as the program (2026-12-29)

Why. Three aims ran through the work: (1) a likelihood that handles disagreement and the unclear answer better,
(2) a graph of entity relations as the objective reading of a text, with each reader's transformation of it
explaining their label, and (3) the graph as guidance for a model's weights, for interpretability and accuracy.
Where they stand:

- (3) is spent for accuracy where labels are plentiful. Graph heads inside the encoder buy nothing on MHS (level at
  lambda 0.1, worse above), +1.3 macro-F1 on Latent Hatred that one control seed carries, and a soft graph that
  helps White against a frozen embedding, partly through in-domain fine-tuning (report/graph-heads.md). The
  low-label regime (label curves at 500 and 2,000) was never run, and the relation head does recover the canonical
  families untold, so the interpretability half is not closed.
- (1) is established and modest. The two-parameter heads beat point-mass heads by 0.02 to 0.04 nats on every
  feature set, XGBoost included (0.446 to 0.421 on the graph), and tie beta-binomial; the probit's advantage is
  structure: ordered levels (the latent orders comments with the IRT score at 0.80 from no / unclear / yes alone),
  rater severity inside the latent (0.383, the best non-joint vote model), the comment effect in the joint model
  (-0.018 nats). "Unclear as its own level against unclear counted as no" was never tested head to head. Its
  general program moves to ../ml/gaussian-classification (PLAN.md, "Gradient boosting with the grouped
  likelihood"); here it is the likelihood of (2).
- (2) has the strongest evidence: the joint model is the best vote model here (0.358 with text, 0.390 from the
  graph alone, against 0.383 and 0.412 for the boosted probit, every seed); the weight per edge is its largest
  effect (0.027 to 0.048 nats over a weight per edge type); deniability lowers it monotonically; one rater axis
  carries ideology; on D3CODE the population reweighted to each region reproduces its verdicts (r = 0.99). Its
  weak points are below, and they set the order.

Order: the claim first (5), then its test (4), so that the experiments after them (1, 2, 3) are read against a
stated claim rather than chosen by what moved.

5. Done 2026-12-29: report/one-graph-many-readers.md (the claim, four predictions, five refutations, the worked
   figure on a linking comment with 786 held-out raters, every number for and against; experiments/one_graph_figure.py).
   The claim, stated so it can fail. What is invariant across readers: the graph (topics, relations, carriage,
   deniability, the words that carry them), read once per text. What belongs to a reader: the weight of each edge,
   the reader's position on the axes that scale those weights, a threshold, and the question asked (hate, toxicity,
   offensiveness). Evidence on each side, gathered in one place (report/one-graph-many-readers.md): the weights do
   not carry across questions or corpora (Latent Hatred's crowd 0.71 AUC from MHS's rich weights against 0.78 from
   coarse dimensions; D3CODE's offensiveness ignores the edges the MHS hate item uses), which is what the claim
   predicts and must be said as such; within a corpus one axis suffices on MHS (17 ratings per rater). Deliverable:
   the claim and what would refute it, a worked figure (one comment, its graph, two raters' weights on its edges,
   their predicted and observed votes), and the list of numbers that support or cut against it.
4. Done 2026-12-30: report/explanations.md (experiments/explanations.py). (a) by bootstrap over training comments
   (twenty refits; Laplace is wrong at an early-stopped MAP): a single edge's weight has an interval as wide as
   itself, carriage's ordering holds in all 20; between two raters of one comment the top edge's term excludes
   zero in 12.0% of pairs, the threshold difference in 50.4%. (b) on 4,234 pairs of held-out comments differing in
   one edge and nothing else the model reads: the attribution to that edge is calibrated (1.07 [0.79, 1.41] of the
   observed effect), deniability steps move the yes share 17 to 21 points against 11 to 14 predicted, edges + text
   0.726 against text 0.695 and graph 0.571; the rater-type contrast predicted at r 0.31. (c) scoped and costed in the report (200 comments, 400 edits, 60 raters, about
   USD 940); to run only for the causal question on carriage. The explanation holds between comments, not between
   raters, at MHS's depth. Original plan:
   Explanations that can be wrong. u_ij is a sum over a comment's edges, so the difference between two raters'
   predicted votes decomposes exactly into per-edge contributions; that is the explanation. Three tests of it:
   a. Intervals. Extend the sampler (ihl.joint, now over raters) to the edge weights, or a Laplace approximation
      at the MAP, so every per-edge contribution carries an interval; report how many explanations survive it.
   b. Observational counterfactuals, no new labels. Pairs of MHS comments whose graphs differ by one edge (same
      topics, one relation or carriage changed; found by graph matching over all 39,565): the model predicts how
      each rater type's vote share differs between the two; the raters who rated them say how it did. Scored as
      the correlation and calibration of predicted against observed per-type differences, against a text-only
      model's predictions for the same pairs.
   c. Interventional counterfactuals. Opus rewrites a comment to change one edge only, re-graphed to verify that
      only that edge moved; the model's per-rater predictions for the edit are its claim. Validation needs new
      human ratings of the edits from raters with known positions (a small paid panel, scoped and costed before
      any run), so (c) is designed after (b) shows the decomposition holds observationally.
1. Done 2026-12-30: report/finetune-residual.md (experiments/finetune_residual.py) and the Latent Hatred test in
   report/one-graph-many-readers.md (experiments/lh_edges_query.py). The fine-tuned backbone as the residual: 0.351
   nats, 0.011 below the backbone alone on every seed, the residual alone equal to the backbone; "beats the
   fine-tune and explains it". The full edge reading of Latent Hatred's crowd: 0.825 AUC (coarse edges 0.841, the
   45 columns 0.835) against Opus told who the judge is 0.856; the gap does not close, the graph adds 0.016 to Opus
   in a stack. Original plan:
   The black-box gap. The backbone fine-tuned on the votes alone reaches 0.362 nats (report/graph-heads.md), 0.004
   from the joint model with Opus's edges and the frozen text residual (0.358). Put the fine-tuned backbone (the five
   saved control models, outputs/graph_heads/control_seed<k>.pt; inference only) in as the joint model's text
   residual beside Opus's edges. If the edges still add, the claim is "beats the fine-tune and explains it"; if not,
   "matches it, with every rating explained by named edges". CPU fits after one inference pass. Added 2026-12-29,
   from the report's first refutation: the joint model's full edge reading (node, relation phrase, carriage) fitted
   to Latent Hatred's crowd on the final-assessment split, against Opus told who the annotators were (0.857 AUC)
   and the 45-column query (0.836). If the full reading closes the gap, the judge-aware reading was weights on the
   one graph; if not, something Opus does when it knows the judge is not.
2. Done 2026-12-30: report/wikitalk.md (ihl.wikitalk, experiments/wikitalk_graph.py, experiments/joint_wikitalk.py;
   ihl.joint init_cuts). 14,000 toxicity and 6,000 attack comments graphed with the v8 prompt on the subscription
   lane (19,991 graphs), 579 toxicity and 523 attack workers with 100 or more ratings holding 60 to 70% of the
   ratings. Priors re-chosen on validation over five seeds (lam_b 100 for toxicity, 3 for attack and aggression;
   lam_z per K). K = 2, 4 and 8 within 0.002 nats of K = 1 on all three questions, with and without the auxiliary
   item (the threshold and one axis worth 0.040 on attack, 0.027 on aggression, 0.002 on toxicity); the deepest
   workers gain the least from any rater term; the group term over the 12 protected-group nodes shrunk to nothing.
   Attack-fitted rater parameters (single-question fits) frozen into the aggression model beat the aggression-fitted
   ones (1.75 of the gain; the reverse 0.22); the independently fitted thresholds correlate 0.4 and the axes 0.6
   across questions. The corpus's worker ids do not link the toxicity and attack files (surveys of
   shared ids agree at chance; leniency correlates -0.01 across, 0.84 within), so the toxicity-to-attack test is not
   available on any sample; the first-pass numbers for it (r 0.05) were between strangers. Original plan:
   Wikipedia Talk: is a reader's transformation more than one axis? MHS raters average about 17 ratings, too few
   for a second dimension to show. Wikipedia Talk Toxicity (Wulczyn et al. 2017; 159,686 comments, 1,598,289
   ratings, 4,301 workers, median 428 ratings per worker, gender / English first language / age group / education
   for 83% of workers, CC0 on figshare) and Personal Attacks / Aggression (115,864 comments, 4,053 workers,
   median 242, attack and aggression 1,365,217 annotations each; whether the same
   worker answered both on a comment is the first thing to check) give the depth. Steps: fetch; choose the comments that concentrate ratings on the heaviest
   workers (20,000 comments carry about 200,000 ratings, 46 per worker if spread evenly; count per worker before
   graphing); graph them
   with the v8 prompt on the subscription lane (about $0.02 a comment, $400 notional for 20,000; the full 160,000
   about $3,200, only if the sample shows a second axis); fit the joint model with K = 1 to 4 rater dimensions and
   score held-out ratings of seen raters (the test MHS could not pass); then, if the same workers answered attack and
   aggression on the same comments, the cross-question test the corpus alone allows: whether a worker's axis
   carries from one question to the other is measured within one rater pool, where MHS and D3CODE could only
   compare pools. Incivility is not hate, which the report says up front; the claim in 5 is about readers, not
   about hate.
3. Done on D3CODE 2026-12-30: report/group-axis.md (experiments/joint_groups.py; ihl.joint n_groups, group_demog,
   group_mode). A free (rater, group) term is shrunk to nothing at 24 ratings per rater; read from demographics it
   recovers a third to two fifths of the Muslim miss (Arab Culture 0.494 to 0.544 against 0.615) and tightens the
   regional cells (r 0.884 to 0.919) at no likelihood gain, and only added to the utility, not as a factor, because D3CODE's pool
   weighs edges at nothing. On Wikipedia Talk (report/wikitalk.md section 5; 7.7% of hostile edges at a protected
   group, 3% of a worker's ratings) both forms are within 0.001 nats of one axis at depth: the limit there is
   coverage, and no surveyed per-rater corpus has groups as targets at that depth. Original plan:
   A rater embedding per target group. D3CODE's regions show a sensitivity to comments about Muslims that one axis
   misses. A rater's scale on edges toward group g as a shared axis plus a low-rank group term, shrunk toward zero;
   fitted on D3CODE, then on Wikipedia Talk's sample if it has the group coverage, against one axis.

## Reading the residuals (2026-12-30)

Why. The program above was run on aggregates: nats per vote, paired differences, correlations between fitted
parameters. None of it says what the model gets wrong, on which comments, for which readers, or whether the
misses are the graph's (an edge Opus did not draw, or drew and the pool weighs wrongly), the reader's (a rater the
threshold and axis do not place) or the votes' (a split the model calls with confidence, or a confident model
against a split crowd). The joint model scores every rating as its own observation through a probit on one latent
utility, so there is no majority label anywhere in it and the natural residual is a comment's observed yes share
against the share the model predicts for its raters, integrated over the comment's draw; the per-rating residual
is the vote's probability. Both are already computable from saved checkpoints; no fit is needed. Each item below
reads examples and writes what it found into report/ with the comments paraphrased (README, data rules: text is
printed to the terminal for the writer and never saved), and the counts by category beside them.

1. Done 2026-12-30: report/residuals.md (experiments/residuals.py mhs). The costliest reading is a slur in a post
   whose act is not hostile to the group it names: raters 0.69 yes, graph arm 0.27, 0.81 nats of excess per vote
   (five times the rate), 7.8% of the misfit from 1.5% of the ratings, found over the whole test set from Opus's
   own context notes; 28 of the 50 worst ordinary comments, 35 with quoted and reclaimed uses; the fine-tuned
   residual recovers most of it. Slur-bearing stated hostility at Asian and Hispanic targets read at 0.54 to 0.78
   against 0.92 to 0.95 observed; bare declarations of hatred get 30 to 60% yes and the pool predicts it. The
   split is placed on the threshold (within-comment AUC 0.69 against 0.58 from the survey; threshold fifths
   monotone, axis fifths flat on linking comments). The rater term is worth 0.015 nats per vote, more with depth,
   and hurts 49% of raters, the inconsistent ones. Next from it: a slur-use edge in the graph and a refit.
   Original plan:
   The MHS residual list (experiments/residuals.py; report/residuals.md). On the test comments of the five seeds,
   with the graph-only joint model (rater_scalar+comment), the model with the fine-tuned text residual
   (ft_text+comment) and the text-only model (ft_text_only+comment): (a) comments ranked by the gap between
   observed and predicted yes share, the worst fifty read and sorted by whether the text residual closes the gap
   (something Opus's graph does not carry) or does not (something neither sees), with the edges the graph did draw
   listed beside each; (b) the split itself: comments where the model is confident (predicted share under 0.1 or
   over 0.9) and the raters divide, and comments where the model predicts a division and the raters agree, against
   the rater-side decomposition (whose threshold or axis the model misplaces); (c) raters ranked by per-vote NLL
   relative to the population's on the same comments, with their depth. Category counts for the fifty, and the
   share of the total excess NLL each category carries, so the next fix is chosen by what it would buy.
2. Done 2026-12-30: report/residuals.md section 6 (experiments/residuals.py wikitalk --task attack|toxicity). The
   omitted word is profanity: profanity with no hostile edge toward an individual is the costliest cell on attack
   (raters 0.61, pool 0.27, 0.51 nats per vote, ten times the rate, 18% of the excess from 1.9% of the ratings) and
   on toxicity (0.55 against 0.23, 0.59 per vote); 40 of the 80 worst comments are profanity in praise, laughter, a
   quoted title or a complaint about a thing; the pool over-predicts hostility at absent parties and civil insults
   and under-predicts shouted or sworn anger at an editor. The split is on the threshold on attack (within-comment
   AUC 0.77 against 0.55 from the survey) and barely placed on toxicity (0.59 against 0.53). One vote in ten is
   cast against the comment's majority and carries half the NLL; the rater term earns almost all its gain on those
   votes; the deep workers' worst votes are lapses (36 and 37 of 40 against the majority) and the term hurts 56% of
   the deepest workers on toxicity. Original plan:
   Wikipedia Talk the same way (the same script on outputs/joint_wikitalk), on attack, where the threshold and
   axis are worth 0.040 nats, and toxicity, where they are worth nothing: the deep workers' worst-predicted votes
   are the test of what one axis and a threshold leave out at depth, read against the surveys.
3. Done 2026-12-30: report/residuals.md section 7 (experiments/residuals.py lh; the full_edges predictions refit and
   saved, AUC 0.8251 as before). The disagreements are even (417 Opus right to 375 edges right at 0.5; 53% to 47%)
   and the 0.03 of AUC is in the ranking of the middle (the edges over-predict their upper deciles). Opus wins white
   grievance 71 to 19 (the graph draws advocacy of white identity as supportive edges, the pool weighs them at
   nothing, the code counts the advocacy as hate) and stereotypes carried by shares through implied deniable
   edges; the edges win threats 56 to 3 (Opus puts threatening posts at 0.49) and immigration policy and political
   insults the crowd labeled hate, which Opus predicts the crowd would not. What Opus knows that is not an edge
   is the annotators' code and the crowd's departures from it. Original plan:
   The Latent Hatred miss list. On the 3,985 test posts, the full edge reading (outputs/preds/lh_edges_query_full_edges.npy)
   against Opus told who the judge is (data/exp2/opus_crowd_lh_test): the posts where they disagree, by which one
   the crowd sides with, tabulated by the graph's carriage, deniability and target type and by the implicit-hate
   class; the fifty where Opus is right and the edges are not, read for what Opus knew that is not an edge as
   drawn. This is the one refutation that stands, and the only corpus here with a single consensus label.
4. Done 2026-12-30: experiments/draw_figure.py draws report/figures/one_graph_figure_{mhs,wt_attack,miss}.svg from
   the results JSON (one_graph_figure.py generalized to Wikipedia Talk and to unanimous comments): the graph once
   with the pool's weights, the two readers' utilities as waterfalls against the cutpoint, the raters in fifths.
   The MHS comment's split is on the threshold; the Wikipedia Talk attack comment's (three hostile edges at another
   commenter, two deep workers) is on the axis that scales the edges; the miss (one supportive edge, three hate
   votes) has no reader parameter that reaches the cutpoint. report/residuals.md section 8. Original plan:
   The worked figure, drawn. experiments/one_graph_figure.py already writes the decomposition for one comment and
   two raters as a table; draw it (SVG under report/figures/, from results JSON, no text): each edge's pool weight,
   the same edges after each rater's scaling, the non-edge term, each rater's threshold, the resulting utility
   against the cutpoints, the predicted and observed level, two or three raters side by side so the disagreement
   is placed on the threshold or on the axis. One MHS comment from the figure in report/one-graph-many-readers.md,
   one attack comment from Wikipedia Talk with a deep worker, one residual-list miss from item 1.
Order: 1, 2 (one script), 3, 4. Each item its own PR in the standing loop. All four done 2026-12-30 (PRs 21 to 24).

## The word-use edge (proposed 2026-12-30; derived and fitted on MHS 2026-12-31)

Status 2026-12-31: step 0 of the labeling plan is done (experiments/word_use_edge.py; report/residuals.md section 9).
Derived from the context notes and network labels, no new labels: graph-only -0.011 nats [-0.014, -0.009], the
slur-in-a-non-hostile-post cell 0.27 -> 0.55 against 0.68; beside frozen text -0.0020, beside the fine-tuned encoder
-0.0014 (one seed of five carries it). Items 1 (a labeled pass) and 3 (Latent Hatred) below are still open;
Wikipedia Talk has no network labels, so its profanity edge needs the labeled pass.

Why. The residual lists (report/residuals.md) put the largest single cost in every corpus on a word the graph does
not draw: a slur in a post whose act is friendly on MHS (raters 0.69 yes, the graph 0.27; 7.8% of the misfit from
1.5% of the ratings), profanity with no hostile act toward an individual on Wikipedia Talk (18% of the attack
misfit from 1.9%), and on Latent Hatred white-identity advocacy drawn as supportive edges the pool weighs at
nothing (30% of Opus's wins). The pool reads the act; the raters read the act and the register. The drawn figure
(section 8) shows the miss from the model's side: with one supportive edge, no threshold or axis reaches the
cutpoint. The fix is on the graph side, not the reader side. Labeling and refits cost; ask before the campaign and
before the fits.

1. The edge. One new own-edge kind, "uses the word", with the word's class (slur for a named group, profanity,
   coded term), the group the word names, and the use (hostile, addressed to the target, in-group, quoted,
   reclaimed, reported, none of these). Drawn by the same reviewer at the same depth as the other edges, as a
   second pass over the saved graphs (the context_notes already carry term/means for most of these), so no
   existing edge changes. Deniability and valence as for other edges. Cost: one short Opus pass over the MHS and
   Wikipedia Talk test comments first (the residual cells), the whole corpora if it pays.
2. The fit. The joint model with the new edge among the others (w(h_e) learns its weight, M its axis scaling);
   no model change. Measured where the residuals said: the slur-note cells and the profanity cells, the top-50
   lists, within-comment AUC, the per-rater gain; overall nats per vote beside them. The prediction, from the
   figure: the in-group slur cell moves from 0.27 toward 0.69 and the profanity-no-act cell from 0.27 toward 0.61,
   with the cost elsewhere near zero because the edge is absent elsewhere.
3. Latent Hatred. Before any relabeling, read the fitted weights for supportive edges toward white people and
   toward immigration restriction in the full_edges fit (experiments/lh_edges_query.py): whether they are near zero
   because the pool holds them there or because the label is rare. If near zero, a white-identity-advocacy node
   (the inventory already has the group; the relation is "advocates for") read as a stated edge with its own weight
   is the candidate; the mirror check is that the immigration-policy posts the edges already win do not move.
4. Record. report/residuals.md gains a section "After the word-use edge" with the same cells before and after;
   README Results; the worked figure redrawn for the miss comment once the edge exists (the same three panels, now
   with an edge the reader can reach).

## Severity on the edge (2026-12-31)

Why: report/architecture-review.md section 7. The pool weight is a residual of the comment-level dimensions, so a
call for killing can weigh less than an insult and support that serves a hostile act counts against hate; sign
constraints move the problem, removing the dimensions fixes the ranking at 0.005 nats. Proposed 2026-12-31; steps 1 and 2
run 2027-01-01:

Status 2027-01-01: step 1 done (experiments/edge_severity.py; all 38,740 MHS posts with an own edge, $210 notional;
edge max against the comment's harm pathway Spearman 0.889, exact 0.878). Step 2 fitted (report/architecture-review.md
section 7, "Severity on the edge, fitted"): edge_sev_dims_out+comment reads right (violent edges about twice the
rest, grave-harm negatives 43% -> 3%) at +0.0018 nats against the reference; edge_sev+comment (dimensions kept)
-0.0014 with unchanged weights; the serves flag buys nothing. Open: the serves link as an arc rather than a flag,
the waterfall figure redrawn on edge_sev_dims_out, and step 3 (decoder heads).

1. A second pass over the saved MHS graphs (the supportive audit's form: the post, its drawn edges, one short
   structured answer): per own edge, harm pathway and mobilization on the edge (the comment's ordinals, scoped to the
   act), and for each supportive edge the hostile edge it serves, if any. About $250 notional for all of MHS; pilot
   200 posts first for agreement with the comment-level dimensions (their maximum over edges should track them).
2. Refit with the per-edge severity in edge_cat and the "serves" link as an edge-to-edge arc (the ctx arm given the
   arc instead of learning it), the comment-level dimensions out; success is dims_out's ranking at the reference's
   NLL or better.
3. The graph decoder (report/graph-decoder.md) gains the per-edge severity and the serves arc as heads, so the
   local model carries them (the labeling direction's exit).

## Long run: the stuff of thought in attention

Not this repo's program; recorded so it is not lost. Pinker (The Stuff of Thought, 2007), after Talmy's force
dynamics and Levin's verb classes, argues that grammar encodes a small physics of the world: space, time,
causation, force, substance against object, containment, path and goal, and that verb alternations expose it
("load hay into the wagon" against "load the wagon with hay", where only the second says the wagon ends up full;
dative, causative and locative alternations; count against mass; telic against atelic). The question: do larger
language models carry that conceptual structure where it can be read off, and does it have a grammar a CYK-style
parse over attention recovers?

1. Data: the book's examples and Levin's (1993) English Verb Classes and Alternations as the systematic source
   (alternations by verb class, with the grammatical and ungrammatical forms), categorized by the conceptual
   distinction each one turns on, then extended by templates and by generation, each generated item checked by a
   second model and a sample by hand. Short examples quoted for research; no bulk text of the book committed.
2. Probes in open models with attention access (the 8B to 70B class): whether the distinction is linearly readable
   from the states at some layer (the holistic reading of "the wagon with hay"; the endpoint of a telic verb),
   whether acceptability tracks it, and whether the structured parsers here (ihl.wordstruct: matrix-tree
   dependencies, the CYK chart) recover a constituent structure from attention whose labels are the conceptual
   categories rather than syntactic ones. The encoder-probes result is the warning: the structure may live in the
   states and not in the attention, and a supervised routing ceiling is the test of whether the model uses it.
3. Efficiency: which tokens and relations are represented the same whatever the context, and which change. Measure
   per layer the variance of a token's state across contexts and of each head's pattern across inputs, and relate
   both to the conceptual categories. The hypothesis for a mixture-of-experts or mixture-of-depths variant: the
   context-invariant part (a verb's frame, a noun's substance or object status) can be computed once or routed past
   layers, and the context-dependent part (which argument fills which role) is where experts and depth are spent.
   Mixture-of-depths (Raposo et al. 2024), early exit and layer skipping are the prior art to place it against; the
   new thing would be a linguistic account of which tokens they route around.

## The paper and its positioning (proposed 2026-12-30)

Why. report/prior-art.md (134 fetched references in report/references.bib) places the joint model. The item-level
reader, a . x_i + z_j . N x_i + b_j under an ordinal link, is Matchbox (Stern et al. 2009), the random-weights LLTM
(Rijmen and De Boeck 2002) and Gerrish and Blei (2011) over again, and b_j is MHS's own many-facet Rasch severity
(Kennedy et al. 2020). What no work found has: the item entering only through a typed relational graph drawn once
without labels, pooled per-edge weights, and the graph reused across pools and questions. The nearest works are
Oesterling et al. (FAccT 2026: flat LLM concepts, an independent logistic reader per DICES annotator) and Maurer et
al. (2026: surface features x annotator covariates on MHS and D3CODE). The per-edge rater gating exp(z_j . M h_e),
the one term without a precedent, is the smallest measured effect (+0.002 to +0.006 nats on MHS), so the paper leads
with the graph and its reuse, not with the gating. The items below are the rows a reviewer will ask for, each a
named prior form fitted on our data. CPU fits on saved graphs unless marked; ask before any labeling.

1. The precedent forms as arms, on MHS, D3CODE and Wikipedia Talk attack, one table:
   a. Matchbox form: the rater axis reads the summed edges linearly, z_j . P sum_e h_e, with no per-edge gating
      (Matchbox's item trait is linear in the item's features); and the axis on the non-edge features only
      (M = 0). Against the full model; isolates the gating.
   b. Wikipedia Talk attack's 0.040 nats split between the threshold and the axis.
   c. Oesterling form: an independent L2 logistic or ordinal reader per worker over the 45 columns, against the
      shared axis, on Wikipedia Talk's deepest workers, by ratings per worker (at what depth, if any, independent
      readers overtake one axis).
   d. Maurer form: surface linguistic features (elfen) x demographics in a multilevel ordinal model on MHS and
      D3CODE, against the graph in the same model.
   e. Latent items (Welinder 2010, OrdRec): an ordinal matrix factorization with no item features, scored on seen
      comments, beside the fine-tuned text residual. The rating-only reader the recommendation side calls CF.
   f. Jradi form (labeling; ask first): Opus rates the 10 MHS survey attributes for the test comments, and the joint
      model reads those 10 scores in place of the graph. The test of a relational graph against ten flat scores.
   Status 2026-12-30: a to e done (report/prior-art.md, section 7): the gating is within 0.002 of the Matchbox form
   everywhere; attack's rater side is 0.033 threshold and 0.0065 axis; independent readers are the weakest at every
   depth; surface features lose to the graph; CF beats the graph only at 24+ ratings a comment and graph + CF beats
   both. f waits on approval (NEXT.md, "Labeling plan, best guess", step 2).
2. Searches left (report/prior-art.md section 6): forward citations of the nearest works from 2025 on (needs an
   OpenAlex key; through paper-atlas once its seed-set scope exists), and explanatory many-facet Rasch with item
   covariates in the psychometrics journals.
3. Optional host shared with the nearest work: DICES-350 (350 conversations, 123 raters, fully crossed). The v8
   prompt would need a conversation variant; scope and cost before any run.
4. Draft. Outline from the core rows of report/README.md, the claim order of report/prior-art.md section 3, related
   work from its tables. Rules: a reference enters the draft only from report/references.bib (fetched records); a
   sentence about a cited model is checked against that paper's text before it is kept; numbers come from results/
   JSON. Venue: an ARR long paper (ACL or EMNLP) or TACL; the NLPerspectives workshop as the short version.

Coordination. paper-atlas becomes the citation source and one-graph-many-readers carries the model to
recommendation; the requests to paper-atlas (a seed-set scope, a bib export, ACL Anthology as a source) are in
../one-graph-many-readers/DESIGN.md, "Coordination with paper-atlas".

## Labeling plan, best guess (2026-12-30; to revise after report/architecture-review.md)

Where labeling stands. v8 graphs for all of Latent Hatred (21,480), MHS (39,565), D3CODE (4,554) and the Wikipedia
Talk sample (19,991); network labels for all of MHS (39,565 + 2,000 blind) and the Latent Hatred binary posts
(20,382 + 2,000 blind); the node inventory (950 names) and the canonical relations (439). Notional rates on the
subscription lane: a v8 graph about $0.012 a post (report/wikitalk.md), a network label about $0.019 (MHS, $747).

What the evidence says about where labels pay. Every gain so far came from the item side drawn by the reviewer (the
edges: +0.035 to +0.066 nats on MHS; the graph beside a fine-tuned encoder: -0.011), and every residual list puts the
largest miss on a word the graph does not draw (report/residuals.md). The encoder-side heads trained on the network
labels bought nothing on MHS (report/graph-heads.md), and no model reads the network labels at test time. So the
next labels should go where the graph misses, and no more network labels should be bought until something reads
them.

In order, each with its gate:

0. No labels: derive before drawing. The word-use edge (section above) in a first version from what is already
   drawn: the context_notes term and meaning (the slur cells of report/residuals.md are defined by them) and the
   network labels' verbatim words with their device (coded_term) on MHS. Add it as an edge kind in the joint data,
   refit rater_scalar+comment, read the slur and profanity cells before and after. CPU and a few GPU fits; no
   spend. Gate for step 1: the derived edge moves the cells but leaves misses the notes do not cover (profanity on
   Wikipedia Talk has no network labels, and the notes are not written for profanity).
   Done 2026-12-31: the cells move (graph-only -0.011, the friendly-slur cell 0.27 -> 0.55); beside text the gain
   is 0.001 to 0.002. The gate for step 1 holds for Wikipedia Talk.
1. The word-use pass, small. A short Opus second pass over saved graphs that adds the word-use edge (class, group
   named, use), Wikipedia Talk attack (5,993 comments) and the MHS comments with a slur or profanity note first;
   about $0.005 to $0.01 a comment notional (short output, the graph given), under $100. Pilot 200 first for the
   rate. Ask before the campaign. Gate: the review's decision 2 (an edge kind in v8, or a predicate in the network
   schema).
2. Arm 1f, the Jradi form. Opus rates the ten MHS attributes directly (flat scores, no graph) for all 39,565
   comments, the comparison a reviewer of the paper will ask for (NEXT.md, "The paper and its positioning"). Short
   output; estimate from a 200-comment pilot, likely $150 to $300 notional. Independent of the review; ask first.
3. The source-told pilot on White. A few hundred Stormfront sentences graphed blind and graphed told the source
   (NEXT.md, "Datasets to capture"): measures how far the speaker prior moves the graph. About 600 graphs, under $10.
   Settles a schema question before any new corpus is labeled.
4. SBIC, captured then graphed. Fetch, split and text baselines first (no labels). Then v8 graphs for all 44,671
   posts (about $550 notional) if decision 1 keeps v8, or the network schema (about $850) if the review moves the
   graph to it. Its human implied statements check the predicates, and its per-worker rows make a third host for the
   joint model. Gate: decisions 1 and 2, and step 3's answer on the source.
5. Held:
   - network labels for D3CODE and Wikipedia Talk (about $90 and $380): only once a model reads network labels and
     wins with them on MHS;
   - the interventional pair study (about $940, report/explanations.md): only for the causal question on carriage;
   - more of Wikipedia Talk (the full 160k toxicity set, about $3,200): no question needs it;
   - DICES conversation graphs: only if the paper's venue wants a head-to-head with Oesterling et al. on their data;
   - DynaHate, Ethos: after SBIC, as in "Datasets to capture".

What the review can change. Decision 1 (which graph is the graph) sets the schema for steps 1 and 4; decision 3 (the
chart supervised by the network labels) would make the MHS network labels the most used labels in the repo and could
justify labeling D3CODE for a second host; decision 2 may make step 1 unnecessary.

Direction (2026-12-31). Labeling spend that makes the graphs cleaner or the predictions more accurate is approved;
the aim is to need less of it. Every labeling step above is to be read as training data for a local model, with its
exit stated:

- The word-use edge: once derived (step 0) or labeled (step 1), a head on the local graph predictor
  (graph_predict_model.py, the ModernBERT-large multi-head model at 3.82 of 45 wrong) predicts it, and the joint
  model is refit on the predicted edge; the labeling stops when the predicted edge recovers the cells the labeled
  one does.
- New corpora (SBIC first): a seeded sample graphed, the local predictor fine-tuned on it, the rest drawn by its
  predicted error through dqp (the routed loop of report/routed-rounds.md, dormant since Latent Hatred and MHS were
  graphed in full), stopping when a round's draw no longer moves the predictor.
- The accuracy path with no labels at test time: the joint model on MHS with a local graph in place of Opus's (done
  for the Latent Hatred crowd query, where the predictor's 45 features kept +0.001 of the graph's +0.025; not done
  for the joint model), beside the fine-tuned encoder (ft_text+comment, 0.351). The predictor gives the 45 flat
  features, not named edges (its node head reached recall 0.16, report/small-graph-model.md), so the joint model's
  edges would come from the soft-graph export (graph_export.py, per-token edges; no MHS export exists yet) or the
  word-to-graph parser, whose v1 already reads the votes at 0.361 from the words alone. If the local graph keeps most of the edges' 0.035
  nats, the system is local end to end and interpretable through its edges.
- The long-run question of attention as parsing (NEXT.md, "Long run: the stuff of thought in attention", and the
  CYK chart arm in report/architecture-review.md section 3.3) is where the local graph would come from the encoder
  itself rather than a separate predictor; the review decides whether the chart is trained as a supervised parser on
  the network labels first.

## The graph decoder, staged (2026-12-31; report/graph-decoder.md, architecture-review.md section 8)

A 2-layer Transformer after the frozen final token states, trained on the graph alone (stage A: network-label tags,
nodes from token-embedding-initialized memory, biaffine arcs, relation vectors and the linked v8 edge attributes),
then read by the raters frozen (B), then unfrozen (C), then with the backbone's top layers (D). Done: A over five
seeds (above the frozen probes on tags and arcs; carriage not learned; relation retrieval weak), B over five seeds
(0.3701: level with the votes-only parser wg_l0 0.3708, 0.004 ahead of text, 0.009 behind wg_l01). Next, in order: C needs
GraphDecoder.aux_loss (the stage-A loss inside J.fit), about 3 hours for five seeds; D needs the backbone inside the
encoder path, 4 to 7 hours for five seeds, to be asked before launching. Keep the ledger in architecture-review.md
section 8 current as each stage changes what is read.

Proposed before C (2027-01-01; architecture-review.md section 9): stage A2, the decoder with an embedding per
relation between words (pair embeddings r_ij, d 128, anchored to a static relation table) beside the entity
embeddings, and heads on r_ij for arc, valence, carriage, type, the per-edge harm, mobilization and violence, the
relation family and the serves link. Graph loss only, frozen states, five seeds (about 20 to 30 minutes each), plus
one variant without the severity heads to probe whether r_ij carries severity it was never trained on. Then B and C
on A2, the reader a rater-query attention over r_ij.

Done (2027-01-01; report/graph-decoder.md sections A2, B2, C2; architecture-review.md section 9), five seeds each:
A2 names the canonical relation (top-5 0.46 of 422) and family (top-5 0.77 of 58) from the pair embedding; B2
(frozen, attention reader) 0.3690, level with B and wg_l0; C2 (unfrozen, A2 loss at 0.1) 0.3662, -0.0028 on B2
with the graph heads kept, still 0.005 behind wg_l01. The held-out severity probe passes for harm and violence (pair
embeddings trained without severity beat the backbone's states for the same spans, 0.488 against 0.429 and 0.384
against 0.341 macro F1), not mobilization. The serves link was not built. Next, to be asked: stage D on C2 (the
backbone's top layers unfrozen) or, cheaper, a word-level channel beside the pairs in the reader, to find whether
the 0.005 gap is the frozen backbone or the span bottleneck; test (3), the MHS decoder frozen and read on Latent
Hatred, D3CODE and Wikipedia Talk with a new reader only.
