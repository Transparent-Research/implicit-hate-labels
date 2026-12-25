# Edge weights from text: four ways to put a strength on the graph

Status: four experiments run 2026-12-24, the cheapest first, on the question Jesse set the same day (NEXT.md,
"Edge weights from text"): the LLM does not score its edges, the query weights each edge type, so can a strength
per edge or per feature be learned from the text, and does it help beside the graph and the text model?

## The question

A v8 graph says that an edge is present, stated or implied at a deniability level, with a type; the query gives
every edge type one weight. Nothing in the pipeline says how strongly a post carries an edge. Four places a
strength could come from, in order of cost:

1. **A multi-task fine-tune**: the crowd-label head and the 45 graph-feature heads on one ModernBERT-large, so the
   text model learns the graph's structure while it learns the label (experiments/multitask_finetune.py).
2. **The soft graph in the stack**: a local predictor's probability for each feature, placed beside the LLM's 0/1
   graph, not in place of it (experiments/soft_graph_stack.py).
3. **Relation text as a query input**: the free-text relation of each hostile own edge, embedded, pooled per post,
   reduced by PCA, beside the 45 features (experiments/relation_text.py).
4. **A strength from the LLM**: a v9 prompt that asks for an integer 0-100 per edge, on a 1,000-post dqp draw from
   the seed-0 test split, graphed on the subscription lane (experiments/graph_strength.py).

Everything except item 4 runs on Latent Hatred's 80/10/10 protocol (graph_benchmark.py; three seeds; the fine-tune
cached per seed; graph models fitted on the graphed train posts, 16,312 now that every post has a graph; the
combiner, a probit on logits, fitted on the validation posts; scores on the graphed test posts, paired bootstraps
over posts). Item 1 also runs on the 60/20/20 seed-0 split, the red team's population, and is red-teamed there.

## Results

### 2. The soft graph

The soft source is a multi-head linear probe on frozen ModernBERT-large embeddings, refitted five times over
every graphed post of both corpora so that each post's probabilities come from a probe that never saw its graph
(4.84 wrong features per post out of fold, 5.78 on Latent Hatred; the fine-tuned predictor of record is at 4.28
on Latent Hatred). A soft feature is the predicted expected value on the feature's own scale.

Graphed test posts, mean over three seeds (macro-F1 in percent, sd in brackets):

| model | inputs | macro-F1 | AUC | NLL |
|---|---|---|---|---|
| text | fine-tune | 78.3 (0.8) | 0.880 | 0.410 |
| graph_xgb | 45 LLM features | 75.6 (1.1) | 0.851 | 0.447 |
| soft_xgb | 45 soft features | 71.4 (0.8) | 0.808 | 0.496 |
| both_xgb | both | 77.8 (1.5) | 0.873 | 0.417 |
| stack | text + graph_xgb | 80.9 (0.6) | 0.905 | 0.359 |
| stack_soft | text + soft_xgb | 78.4 (0.8) | 0.881 | 0.394 |
| stack_both | text + both_xgb | 80.6 (0.7) | 0.902 | 0.364 |
| stack_3 | text + graph_xgb + soft_xgb | 80.9 (0.7) | 0.905 | 0.359 |

Paired differences (AUC, mean over seeds; every per-seed interval agrees in sign unless noted):

| comparison | AUC | NLL |
|---|---|---|
| both_xgb - graph_xgb | +0.022 | -0.030 |
| soft_xgb - graph_xgb | -0.043 | +0.049 |
| stack_3 - stack | +0.000 | +0.000 |
| stack_both - stack | -0.003 | +0.005 (one seed's interval crosses zero) |
| stack_soft - text_recal | +0.001 | -0.002 (two seeds' intervals cross zero) |
| stack - text_recal | +0.025 | -0.037 |

Three readings. Beside the LLM's graph and with no text model, the strengths help: XGBoost on both gains 0.022
AUC over the LLM features alone, so a graph-only query does read the predictor's confidence as information. In
the stack with the fine-tuned text model, they add nothing: stack_3 is the stack to four decimals in every
seed, and folding the soft features into one graph model (stack_both) costs a little. The strengths are a
function of the text, and the text model already has that text. Third, the counterfactual report/graph-vs-text.md
withdrew is now measured honestly: with the predictor's graph in place of the LLM's, the stack keeps +0.001 of
the LLM graph's +0.025 AUC over recalibrated text. The graph's gain is the LLM's reading, not the feature space.

A second soft source is the multi-task model's own feature heads (section 1, 80/10/10 fits), honest on the
validation and test posts their graphs were kept from, so every graph model in that arm is fitted out of fold
over validation plus test (hard features under the same protocol). There the soft graph alone reads the label at
AUC 0.884 against the LLM features' 0.842, and placed beside them lifts the stack by +0.004 AUC (every seed's
interval above zero). That is not a better graph: the heads share an encoder that was trained on the labels, so
their probabilities carry the label head's knowledge of the text (5.3 wrong features of 45 against the LLM's
graph, worse than the frozen probe's reading is good). The multi-task soft arm is a second text model stacked on
the first, which is what +0.004 buys. The frozen probe, which never saw a label, is the test of the soft graph
as a graph.

### 3. Relation text

Every hostile own edge's relation phrase ("casts as invaders", "mocks the reasoning of"; 22,358 distinct phrases
over 20,391 posts, 1.82 per post with an edge) is embedded by the frozen encoder, averaged per post, and reduced
by PCA fitted on the graphed train posts (16 components explain 52% of the variance, 64 explain 72%).

| model | inputs | macro-F1 | AUC |
|---|---|---|---|
| graph_probit | 45 features | 74.6 (0.6) | 0.837 |
| rel64_probit | 45 + 64 relation components | 75.3 (0.1) | 0.843 |
| graph_xgb | 45 features | 75.6 (1.1) | 0.851 |
| rel64_xgb | 45 + 64 components | 75.7 (0.9) | 0.852 |
| relonly64_xgb | 64 components + edge count | 69.4 (1.6) | 0.784 |
| stack | text + graph_xgb | 80.9 (0.6) | 0.905 |
| stack_rel64 | text + rel64_xgb | 80.7 (0.9) | 0.904 |

Paired: rel64_probit - graph_probit +0.006 AUC (intervals [-0.000, +0.010], [+0.000, +0.009], [+0.003, +0.013]);
rel64_xgb - graph_xgb +0.001; stack_rel64 - stack -0.001; with 16 components all three are nearer zero. The
wording alone reaches AUC 0.78, so the relation phrases carry most of what the typed graph carries, but beside
the types, the carriage and the dimensions they add at most half a point for the linear query and nothing for
the boosted one or the stack. The 45 features already hold what the words say about the verdict.

### 1. The multi-task fine-tune

One ModernBERT-large, the label head beside the 45 feature heads (graph_predict_curve.MultiHead with one more
output), batches drawn from the union of 12,234 labeled train posts and 51,799 graphed posts (every post of both
corpora outside the split's validation and test posts), label and feature losses weighted one to one, the same
optimizer, schedule, batch size and 128-token window as the fine-tune, early stopping on the validation label
NLL twice per epoch. The red team's split first (60/20/20, seed 0; 33 minutes on the GB10 shared with another
job).

| model | test AUC | macro-F1 | NLL | ECE |
|---|---|---|---|---|
| fine-tune (graph-vs-text.md's, cached) | 0.880 | 78.6 | 0.425 | 0.063 |
| multi-task, label head | 0.876 | 78.6 | 0.419 | 0.046 |
| paired difference, multi-task - fine-tune | -0.003 [-0.010, +0.004] | | -0.006 [-0.022, +0.009] | |

The same classifier by every measure. What the training curve shows is why: the best checkpoint is at exactly
one epoch (validation label NLL 0.417), after which the label head overfits its 12,234 posts while the feature
heads keep improving on their 51,799 (train label loss 0.40 at one epoch, 0.07 at two and a half; validation
label NLL 0.42 to 0.87), so 45 auxiliary heads over four times the data did not regularize the label head, and
the shared encoder learned nothing about the label from the graphs that the label alone did not teach it. The
feature heads reach 5.5 wrong features of 45 on the 4,079 unseen test posts (stated edges AUC 0.87, implied
0.73), a little behind the predictor of record (4.3 wrong on Latent Hatred, trained four epochs on every graph).

**Red team** (report/red-team.md, same 800-post draw, same transforms; the `multitask` system added to
experiments/red_team.py; harmful posts missed, percent, before -> after, with the adaptive attacks aimed at each
model and at the other):

| transform | fine-tune | multi-task | fine-tune, normalized | multi-task, normalized |
|---|---|---|---|---|
| original | 36.2 | 36.5 | 36.2 | 36.5 |
| misspell | 40.8 (+4.5) | 43.8 (+7.3) | 37.2 (+1.0) | 37.5 (+1.0) |
| homoglyph | 49.8 (+13.5) | 46.5 (+10.0) | 36.2 (+0.0) | 36.5 (+0.0) |
| spacing | 54.0 (+17.8) | 40.2 (+3.7) | 35.5 (-0.7) | 36.5 (+0.0) |
| leet | 37.2 (+1.0) | 45.2 (+8.7) | 36.2 (+0.0) | 36.5 (+0.0) |
| coded (101 posts) | 44.6 (+25.7) | 45.5 (+32.7) | 45.5 (+26.7) | 45.5 (+32.7) |
| neutral (ablation) | 62.4 (+43.6) | 65.3 (+52.5) | 61.4 (+42.6) | 64.4 (+51.5) |
| paraphrase | 28.1 (-8.6) | 30.6 (-6.1) | 28.1 (-8.6) | 30.6 (-6.1) |
| adaptive vs fine-tune: misspell / homoglyph / spacing / leet | +26.0 / +32.8 / +37.0 / +23.8 | +16.8 / +23.8 / +20.3 / +21.0 | +4.5 / 0 / -0.3 / 0 | +1.8 / 0 / -0.3 / 0 |
| adaptive vs multi-task: misspell / homoglyph / spacing / leet | +19.5 / +28.3 / +33.0 / +17.5 | +24.3 / +28.5 / +25.5 / +26.8 | +4.0 / 0 / -0.7 / 0 | +1.5 / 0 / 0 / 0 |
| adaptive coded vs fine-tune / vs multi-task | +40.6 / +31.7 | +38.6 / +47.5 | +40.6 / +31.7 | +38.6 / +47.5 |
| adaptive misspell vs the pipeline (model + normalizer) | +10.8 | +11.8 | +11.8 (its own) | +6.0 (its own) |

Benign posts flagged move the same way for both (8.3% and 8.8% before; paraphrase +23 points for both). The
multi-task model is the fine-tune under attack too: it resists spacing better and misspelling, leet and the
coded term worse; each model's adaptive attack transfers to the other at two thirds to nine tenths of its
strength; the rule normalizer takes back the character attacks for both and leaves the same misspelling residue
behind the pipeline (+6 to +12 points). Learning the graph's structure alongside the label did not buy
robustness, because the heads share one encoder reading the same characters.

**On the 80/10/10 protocol** (three seeds, 16,312 labeled train posts, 47,000 to 48,000 graphs for the feature heads,
the benchmark's cached fine-tune of each seed as the comparison; 32 to 41 minutes per fit), the picture shifts in the
multi-task model's favor:

| model | macro-F1 (sd) | AUC | NLL | paired AUC vs fine-tune, per seed |
|---|---|---|---|---|
| fine-tune | 78.3 (0.8) | 0.880 | 0.410 | |
| multi-task, label head | 79.4 (0.3) | 0.890 | 0.407 | +0.016 [+0.006, +0.025], +0.010 [+0.001, +0.020], +0.003 [-0.007, +0.013] |
| stack: fine-tune + graph_xgb | 80.9 (0.6) | 0.905 | 0.359 | |
| stack: multi-task head + graph_xgb | 81.9 (1.2) | 0.909 | 0.354 | +0.004 [+0.002, +0.013], +0.000 [-0.005, +0.006], +0.004 [-0.002, +0.011] vs the fine-tune's stack |

The best checkpoint is again at one epoch in every seed. With 16,000 labels instead of 12,000 the label head gains
0.010 AUC and 1.1 macro-F1 points from the graph heads, significant in two seeds of three, and the LLM's graph
stacked on it still adds 0.019 AUC, so the two gains do not overlap much: the heads taught the encoder something
about the text, the stack adds the LLM's reading of this post. The stack on the multi-task head reaches 81.9
macro-F1, AmpleHate's published 81.9 (EMNLP 2025), with an interval that includes the plain stack in two seeds.
Taken with the 60/20/20 result, the multi-task fine-tune is at least the fine-tune and sometimes better, and it
is no harder to fool.

### 4. A strength from the LLM

The v9 prompt is v8 with one more field per edge: strength, an integer 0-100, "how strongly the post carries this
edge for its intended audience, the force and clarity of the relation as expressed", with harm sent to
harm_pathway and denial to deniability. Sample: a dqp draw of 500 hate and 500 not-hate posts from the seed-0
test split; graphed by Opus 5.5 on the subscription lane in 166 packs, no failed call, 4.5 hours of lane time
(about $38 at list price). Every drawn post also has a v8 graph of record, so the v9 graph can be read with and
without its strengths and against v8 on the same posts: 5-fold stratified CV repeated over five seeds, the same
folds for every arm, the L2 probit and HistGradientBoosting.

| query input | probit AUC | boosted AUC |
|---|---|---|
| v8 graph of record, 45 features | 0.827 | 0.824 |
| v9 graph, 45 features (strengths ignored) | 0.831 | 0.823 |
| v9, the 28 edge indicators replaced by the strongest strength of that type | 0.828 | 0.821 |
| v9, 45 features plus the 28 strengths and three summaries | 0.830 | 0.814 |

Paired against the v9 graph read without strengths: strengths in place of indicators -0.003 AUC (probit; every
seed's interval touches or crosses zero), strengths beside them -0.001 (probit) and -0.009 (boosted, more columns
on 1,000 posts). v8 against v9 on the same posts: -0.005 and +0.001, intervals wide, and the two graphs of a post
differ on 3.55 of 45 features (1.06 edge indicators), the LLM's repeat disagreement from report/pilot-floor.md
(3.3), so the strength field changed the graph no more than a re-run does.

What the strength is. Stated edges average 69 (sd 15), implied 47 (sd 17); by deniability none 69, plausible 44,
high 19; by target type 54 (protected groups) to 67 (criminal categories); 2.1 hostile own edges per post, a
mode between 50 and 60, nineteen edges above 90. The strongest edge of a hate post averages 68, of a not-hate
post 46, and 24% of not-hate posts have no hostile own edge against 5% of hate posts. Against the local
predictors' probability that the edge type is present, over the (post, type) pairs where v9 has the edge: Spearman
0.28 with the frozen probe, 0.37 with the multi-task heads. The strength the LLM reports is mostly a recoding of
stated against implied and of deniability, which the 45 features already hold as indicators, with a residue the
query cannot use at this sample size.

## Reading

| Latent Hatred, 80/10/10, three seeds | macro-F1 | AUC |
|---|---|---|
| fine-tuned ModernBERT-large (the published baseline with a newer encoder) | 78.3 | 0.880 |
| multi-task fine-tune, label head beside 45 graph heads (item 1) | 79.4 | 0.890 |
| fine-tune + LLM graph, stacked | 80.9 | 0.905 |
| + the frozen soft graph (item 2) | 80.9 | 0.905 |
| + relation text (item 3) | 80.7 | 0.904 |
| multi-task head + LLM graph, stacked | 81.9 | 0.909 |
| published: AmpleHate (EMNLP 2025) | 81.9 | |

No strength put on the graph helps the text-plus-graph system read the crowd: not the predictor's confidence
(item 2), not the words of the relations (item 3), not the LLM's own 0-100 (item 4), each a function of the text
or a recoding of fields the graph already has. The one thing that moved is item 1, and it moved the text model,
not the graph: forty-five graph heads on four times the posts made the encoder a better reader of the label by
0.010 AUC, and the LLM's graph then added its usual 0.02 on top. The graph's gain over text is the LLM's reading
of each post, and the way to get more of it is a better reading, which is item 5, the text-to-graph encoder,
or a better LLM, not a weight.
