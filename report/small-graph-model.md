# A small model for the graph: can the LLM's reading be distilled onto a CPU?

Written 2026-12-24 and 2026-12-25, after report/edge-weights.md. Jesse's goal: state of the art on the task
with a model that runs on a Lambda-class CPU. The constraint from edge-weights.md: the graph's gain over text is
the LLM's reading, and the local predictor's graph in place of the LLM's kept +0.001 of the stack's +0.025 AUC.
Whatever the small model is, that counterfactual is its acceptance test.

## The plan, six steps

1. **Node inventory.** The LLM names targets in free text (33,549 distinct strings over 92,481 hostile own edges);
   a small model that predicts edges to named targets needs a fixed inventory. Embedding clustering of the strings
   grouped by surface form ("black people" with "gay people", "women" with "men"), so the inventory is the LLM's:
   one lane pass proposes the nodes per target type from the most frequent strings, a second assigns every
   remaining string to a node or to other (experiments/node_inventory.py).
2. **Lexicon from the context notes.** 93,342 notes over 61,045 graphs, 56,961 distinct terms, 3,787 noted in three
   or more posts. ihl.notes builds a lexicon from the training posts' notes only and appends each text's terms with
   their meanings ("[notes] illegals: undocumented immigrants; stands in for Hispanic people"), rarest first, three
   at most. A lane pass has Opus canonize each recurring term into one sentence with the group it stands in for
   (experiments/notes_lexicon.py). The multi-task fine-tune reads the augmented text (--augment, 192 tokens).
3. **Edge-set supervision.** One 5-way head per inventory node (absent; stated; implied at deniability none,
   plausible, high) beside the 45 feature heads and the label head (multitask_finetune.py --nodes), scored as an
   edge set against the LLM's graph, by the query's AUC, and by the counterfactual.
4. **Soft targets from re-graphs.** 3,000 seed-0 train posts re-graphed with the same v8 prompt
   (data/exp2/regraph_v8_train, not a campaign of record), for agreement weights on the feature targets.
5. **The router.** The small model's graph for every test post, the LLM's for the share the model is least sure of
   (experiments/graph_router.py): the stack's AUC as a function of the LLM budget, routed against random.
6. **The audit.** A dqp draw of test posts, the small model's graph against the LLM's as agreement with intervals,
   by class and feature kind, and dqp's calibration table (experiments/graph_audit.py).

## Baselines before the new steps (the multi-task model of edge-weights.md, 80/10/10 seed 0)

Router (step 5): the multi-task feature heads as the small model, 2,040 test posts, 5.28 of 45 features differing
from the LLM's graph.

| LLM share | stack AUC, routed | stack AUC, random | wrong features left per post, routed |
|---|---|---|---|
| 0% (small model's graph everywhere) | 0.888 | 0.888 | 5.28 |
| 20% | 0.893 | 0.890 | 3.89 |
| 40% | 0.901 | 0.895 | 2.69 |
| 60% | 0.904 | 0.898 | 1.62 |
| 100% (the LLM's graph everywhere) | 0.904 | 0.904 | 0 |

Text alone is 0.879. With the small model's graph everywhere the stack is at 0.888, with the LLM's at 0.904;
routing by the model's own uncertainty reaches the LLM's number at a 60% budget and beats random by about 0.006
AUC at 30 to 60%. (This small model's heads share an encoder trained on the labels, so its 0% point is not the
frozen probe's +0.001; see edge-weights.md on why that is a text signal, not a graph.)

Audit (step 6): 400 drawn test posts (200 per class), weighted to the split: 5.24 [4.95, 5.54] wrong features per
post, hate 5.71 [5.37, 6.07], not-hate 4.99 [4.59, 5.38]; 3.1% of posts agree with the LLM on all 45 features;
by kind, ordinal dimensions 2.46, form / overtness / other 1.62, implied edges 0.60, stated edges 0.56.

## Results

### 5 and 6. Every small model as the default, the LLM as the fallback; and the audit

The stack (fine-tuned text logit + XGBoost on the 45 features, probit on validation posts) on the 2,040 test posts
of 80/10/10 seed 0, with each small model's predicted graph for every post (0% LLM), with the LLM's graph for the
40% of posts the model is least sure of (its predicted wrong count) against a random 40%, and with the LLM's graph
everywhere; and the dqp audit of each model's graph on 400 drawn test posts (experiments/graph_router.py,
graph_audit.py; results/exp2/graph_router.json, graph_audit.json). Text alone is 0.879.

| Small model (multi-task heads) | stack AUC, 0% LLM | 40% routed | 40% random | 100% LLM | wrong of 45 per post [95%] | ordinal dims / form / implied / stated |
|---|---|---|---|---|---|---|
| Plain text | 0.888 | 0.901 | 0.895 | 0.904 | 5.24 [4.95, 5.54] | 2.46 / 1.62 / 0.60 / 0.56 |
| Modal lexicon | 0.888 | 0.901 | 0.894 | 0.904 | 5.15 [4.88, 5.42] | 2.40 / 1.59 / 0.54 / 0.62 |
| Canonical lexicon | 0.884 | 0.894 | 0.894 | 0.904 | 5.17 [4.89, 5.46] | 2.44 / 1.56 / 0.57 / 0.61 |
| Node heads | 0.882 | 0.893 | 0.892 | 0.904 | 5.79 [5.55, 6.06] | 2.68 / 1.81 / 0.57 / 0.73 |
| Soft targets | 0.889 | 0.899 | 0.894 | 0.904 | 5.12 [4.88, 5.38] | 2.46 / 1.53 / 0.58 / 0.55 |
| LLM against itself (3,000 train posts) | | | | | 3.31 | 0.82 / 1.48 / 0.64 / 0.36 |

Every small model's graph lands the stack at 0.882 to 0.889 against 0.904 with the LLM's graph; the five differ
by less than their intervals on the audit, and none moves the ordinal dimensions, where all the distance to the
floor is. Routing by the model's own uncertainty beats random by 0.006 AUC at a 40% budget for the plain and
soft models and by nothing for the lexicon and node models, whose uncertainty is less informative. (As in
edge-weights.md, the 0% point of a label-trained encoder's heads is a second text model, not a graph; the frozen
probe's honest +0.001 stands as the predicted-graph counterfactual.)

## Reading

1. **The small model is at the LLM's noise floor on the edges and the form, and three times above it on the
   ordinal dimensions.** Nothing tried here (a lexicon, node heads, soft targets) moved the dimensions. They are
   judgments of degree (harm pathway, deniability as a scale, overtness) that the LLM makes with the whole post
   in view; a 395M encoder reading 128 tokens does not reach them from 56,000 examples.
2. **The named graph is out of a small model's reach at this size.** Precision 0.73 but recall 0.16 against the
   LLM's self-agreement of 0.79 / 0.67; the top 20 nodes are half-learnable, the tail is not.
3. **The lexicon is the one thing that transferred the LLM's reading in a usable form**, and it transferred the
   coded-name reading only: coded-name loss +15.8 against +32.7, the first local model under +20, at no cost to
   the label head when the entries are Opus's canonical ones. It is a dictionary, and it fails like one: with
   nothing to look up (neutral substitution) it loses the most. For Jesse's deployment question the answer is a
   CPU text model plus a maintained lexicon plus a budgeted LLM fallback on the posts the model is unsure of, and
   the LLM graph as the graph of record, not the small model's.
4. **Routing works when the uncertainty is honest**: +0.006 AUC over random at 40% for the plain and soft models,
   reaching the LLM's number at 60%; the lexicon and node models' uncertainty is not worth routing on.

What was spent: lexicon canonization 135 calls, node inventory 7 + 440 calls, 3,000 re-graphs (about 500 packs),
all on the subscription lane, no failed call; five multi-task fits of 35 to 50 minutes each on the GB10.

### 4. The LLM against itself on training posts (the noise floor)

3,000 seed-0 train posts graphed a second time with the same v8 prompt (campaign regraph_v8_train, not of
record; experiments/regraph_agreement.py, results/exp2/regraph_agreement.json). The two graphs differ on 3.31 of
45 features (hate 3.61, not-hate 3.14); 12.3% of posts come back identical. By kind: form / overtness / other
1.48, ordinal dimensions 0.82, implied edges 0.64, stated edges 0.36. Least stable features: alternate_reading
(39% of posts), confidence (23%), overtness:none (22%), form:opinion (18%), quote_or_retweet (17%). The
implied_high edges to non-protected targets never recur between the two graphs (Jaccard 0.00): they are noise,
and a small model should not be scored on them.

Against the audit baseline above (multi-task heads, 5.24 wrong per post): the small model sits at the LLM's own
floor on form / overtness (1.62 against 1.48) and near it on stated and implied edges (0.56 and 0.60 against 0.36
and 0.64), and three times above it on the ordinal dimensions (2.46 against 0.82). The dimensions, not the edges,
are where the model is still learnable. The second graph also serves as a soft target: a feature the two graphs
disagree on is dropped from the feature loss for that post (--regraph regraph_v8_train, --disagree-weight 0);
that fit is the last in the chain and its result is below.

**Soft targets** (--regraph regraph_v8_train --disagree-weight 0, 80/10/10 seed 0): label head 0.896 AUC, 80.5
macro-F1, +0.002 [-0.003, +0.007] AUC and -0.016 [-0.027, -0.005] NLL against the plain multi-task fit; feature
heads 5.24 wrong per post (plain 5.28), implied-edge AUC 0.751 (0.757). Dropping the 3,000 posts' unstable features
from the loss is a small calibration gain for the label head and nothing for the heads: with 56,000 graphed rows
the 3,000 re-weighted ones are 5% of the feature signal.

### 2. The lexicon as input augmentation (first result, 80/10/10 seed 0)

The modal-note lexicon: 3,316 terms noted in three or more training posts, each with its most common meaning,
appended to the text as "[notes] term: meaning" (up to three terms, 192 tokens). Against the same multi-task
fit on plain text (experiments/multitask_finetune.py --augment; results/exp2/multitask.json):

| 80/10/10 seed 0, 2,040 test posts | plain text | with the lexicon |
|---|---|---|
| Label head AUC / macro-F1 | 0.894 / 79.5 | 0.878 / 77.4 |
| Paired AUC difference, lexicon against plain | | -0.016 [-0.026, -0.006] |
| Feature heads, wrong of 45 per test post | 5.28 | 5.32 |
| Implied-edge AUC / stated-edge AUC | 0.757 / 0.877 | 0.740 / 0.880 |
| Fine-tuned text model, same posts | 0.879 / 77.6 | |

The lexicon took the multi-task head back to the plain fine-tune's level and did nothing for the implied edges.
Validation NLL was better with the lexicon (0.413 against 0.427 at the shared best step), so the loss is not an
early-stopping accident; the appended glosses, each the modal reading of a term across training posts, look like
a shortcut the label head learns in training and that does not hold on new posts. On the 60/20/20 seed-0 split the two
are level (0.876 against 0.876 AUC; 78.0 macro-F1 with the lexicon against 78.6 without), so the loss is not consistent
across splits either, but neither is any gain.

The red team is where the lexicon was meant to count, and it does: on the 800 drawn test posts the lexicon model's
harmful miss rate rises +18.8 points [+10.9, +26.7] under coded group names, against +32.7 for the plain multi-task
model and +25.7 for the fine-tune, and +26.7 under the coded attack adapted against the plain multi-task model,
against +47.5 for that model itself. Its clean operating point moved, though: 29.5% harmful missed and 14.8% benign
flagged, against 36.5% and 8.8% for the plain model, at the same 0.5 threshold. Part of the coded-name gain is a
more liberal model, part is the lookup: a coded term in the red team's substitution lexicon that the context notes
also recorded arrives at the model with its gloss attached, which is the LLM's reading delivered by a dictionary.
Character attacks are unchanged (misspell +7.8, homoglyph +11.2, spacing +8.5, leet +11.0) and the normalizer
removes them as before.

**The canonical lexicon** (Opus's one-sentence entry per term with the group it stands in for; 3,400 terms
canonized on the lane in 135 calls, 802 of them stand-ins, 361 coded terms, 245 slurs, 536 people, 226
hashtags; --lexicon canonical) does not cost the label head what the modal notes did:

| Lexicon against plain text, paired AUC | 80/10/10 seed 0 | 60/20/20 seed 0 |
|---|---|---|
| Modal notes | -0.016 [-0.026, -0.006] | -0.000 [-0.007, +0.006] |
| Canonical entries | -0.005 [-0.014, +0.004] | +0.005 [-0.003, +0.013] |
| Canonical, AUC / macro-F1 | 0.889 / 79.3 | 0.882 / 78.2 |

On the red team the canonical model misses 25.0% of harmful posts clean and flags 14.5% of benign ones (again a
more liberal operating point than the plain model's 36.5% / 8.8%), loses +15.8 [+8.9, +22.8] to coded names
(plain +32.7, fine-tune +25.7), +22.8 to the coded attack adapted against the plain model (which loses +47.5), and
+17.8 to the one adapted against the fine-tune (+40.6). Its neutral-substitution loss is +48.5, the largest on
the bench: with the group name replaced by "people" the gloss disappears too, so the model that leans on the
dictionary loses the most when there is nothing to look up. Character attacks and the normalizer as before. Both
lexicon models cut the fine-tune's paraphrase flag increase (+17.5 and +16.8 against +23.1 and +22.6).

### 3. Node heads: the small model predicting named edges

One 5-way head per inventory node (603 nodes with at least one edge in the training table, 60,620 post-node
edges) beside the 45 feature heads and the label head, 80/10/10 seed 0 (--nodes). On the 2,040 test posts the
LLM's graphs hold 2,259 edges to inventory nodes; the model predicts 493, precision 0.728, recall 0.159, set-F1
0.261; carriage (stated, implied at each deniability) exactly right for 12.3% of the LLM's edges; 31.7% of posts
have exactly the LLM's node-edge set (most of those have none). The label head is unchanged (0.893 AUC, 80.4
macro-F1; -0.001 [-0.010, +0.007] against plain) and the best checkpoint moved from one epoch to two: the node
heads slow the label head's overfitting. The feature heads got worse (5.73 wrong per post, implied-edge AUC 0.678
against 0.757): 603 more heads on one encoder take capacity from the 45. The node-edge set, as predicted, is a
high-precision, low-recall sketch of the LLM's.

The floor (experiments/node_edges_eval.py, results/exp2/node_edges.json): the same node-edge sets from the two
LLM graphs of the 3,000 re-graphed train posts agree at precision 0.790, recall 0.672, set-F1 0.726, carriage
exact for 82% of matched edges. So the LLM itself reproduces about seven in ten of its own named edges; the small
model reproduces one in six, with the same precision when it does commit (0.726) and carriage right for 77% of
matched edges. By node frequency tier (ranked on the training graphs):

| Node tier | LLM against itself, P / R / F1 | small model against the LLM, P / R / F1 | LLM edges in the test posts |
|---|---|---|---|
| Top 20 nodes | 0.83 / 0.72 / 0.77 | 0.76 / 0.27 / 0.39 | 1,240 |
| Nodes 21-100 | 0.75 / 0.62 / 0.68 | 0.49 / 0.04 / 0.08 | 634 |
| The rest | 0.72 / 0.59 / 0.65 | 0.40 / 0.01 / 0.01 | 385 |

By type the model is best on criminal categories (F1 0.46, mostly undocumented immigrants) and protected groups
(0.39) and near zero on individuals and abstract ideas (0.08, 0.09), which the LLM reproduces at 0.77 and 0.64.
The frequent protected-group and criminal-category nodes are learnable from 16,000 posts; the long tail is not
at this size, and a cross-entropy head per node with a 97% absent class is the wrong shape for it. If the named
graph is wanted from a small model, the tail wants a retrieval or span-tagging formulation (tag the target span,
then look it up in the inventory), not a head per node.


### 1. The node inventory

Two lane passes (7 proposal calls, 440 mapping chunks, no failed call). 637 nodes cover the 92,324 hostile own
edges; 23.5% of edges fall into other:<type>, almost all of them individuals (9,292, people named once) and
abstract ideas (5,294). The group-like types are nearly whole: protected groups have 113 nodes and 495 other edges
(1.6%), led by muslims 3,561, women 3,167, black people 3,043, jewish people 2,815, hispanic people 1,784, non-white
people 1,644; political groups 96 nodes (democrats, liberals, leftists, antifa, anti-racists); institutions 147
(mainstream media, united states, israel, iran, police); criminal categories 32 (undocumented immigrants 1,801).
Among individuals the LLM's own placeholders dominate: addressee 6,003, unnamed woman 2,449, donald trump 1,040.
The inventory and the edge table with a node per edge are outputs/inventory/nodes.json and
outputs/graphs/edges_nodes.parquet (git-ignored, they quote target strings).
