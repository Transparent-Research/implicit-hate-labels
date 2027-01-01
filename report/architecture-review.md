# Architecture review: how data moves through each model (2026-12-30)

A packet for one sitting. It traces each pipeline from the post to the number it feeds, with the code location of
every stage, what is learned there and from what signal, and the result it supports. It ends with the decisions the
review is meant to make and the places where the code, the reports and NEXT.md disagree. The labeling plan that
depends on these decisions is in NEXT.md, "Labeling plan, best guess".

Line numbers are for the working tree of 2026-12-30 (main at b0979ed plus the uncommitted precedent-arm options in
src/ihl/joint.py and experiments/joint_rater_edges.py).

Suggested order (about two hours):

1. Section 1, the joint model, with `src/ihl/joint.py` open beside it (30 min). This is the model every headline
   number comes from; the question is whether the graph is fully used (the 2026-12-25 question).
2. Section 2, the labeling pipeline (20 min): what the reviewer (Opus) writes, what is kept, what is thrown away.
3. Section 3, the encoder-side architectures (45 min), with the CYK chart arm in 3.3 and the attention questions
   (LISA, an MLP over attention) in 3.4. This is the 2026-12-28 review item: approve the style and direction, or not.
4. Section 4, the decisions, and section 5, the inconsistencies (20 min).

Worked examples to look at while reading (no post text is printed by any of them):

- `report/figures/one_graph_figure_*.svg`: three comments through the joint model, the threshold, the axis and the
  cutpoint drawn (report/residuals.md, section 8).
- `uv run python experiments/word_graph.py show --config chart_l01 --seed 0`: the chart arm's Viterbi parse and gates
  for a few test comments (prints text; for the screen only).
- `uv run python experiments/joint_rater_edges.py weights --config rater_scalar+comment`: the fitted edge weights by
  node and relation family.

## 1. The joint model (src/ihl/joint.py, experiments/joint_rater_edges.py)

```
post --(Opus, v8 prompt)--> graph JSON --(cmd_data)--> x_i (16)      edges e = 1..10: node, relation phrase, 14 one-hots
                                                         |                   |
                                                         |          h_e = tanh(cat + node + rel)          (32)
                                                         |                   |
rater j: demographics d_j (52) --> z_j = eps_z + A d_j (axis), b_j = eps_b + c d_j (threshold)
                                                         |                   |
   u_ij = a.x_i + sum_e w(h_e) exp(z_j . M h_e) + z_j . N x_i + b_j  [+ text_i]  [+ s_i e_i, the comment draw]
                                                         |
              ten MHS items, each its own slope and cutpoints (ordered probit); the hate item's slope fixed at 1
                                                         |
           vote NLL per rating, a test comment's votes scored together (Gauss-Hermite over e_i), mean over comments
```

| Stage | Code | In -> out (MHS shapes) | Learned from |
|---|---|---|---|
| Data build | joint_rater_edges.py:156 `cmd_data` | graph JSON -> outputs/joint/mhs_data.pt (built 2026-12-24) | nothing but a PCA |
| x_i | :156 via mhs_graph_heads.mhs_graphs() | the 45 flat columns minus the 28 edge indicators and n_hostile_edges -> (39565, 16), z-scored. Columns: harm_pathway, harm_pathway_mildest, political_extremism, empathy_stance, mobilization, overtness x4, form x5, confidence, alternate_reading | nothing |
| Edges | :133 `edge_tables`, E_MAX=10 (:51) | every own edge of every valence (85,359 placed; 825 comments have none; 1 hits the cap) -> edge_node (39565,10), edge_rel (39565,10), edge_cat (39565,10,14) | nothing |
| edge_cat | :133 | [0:4] carriage (stated, implied with deniability none/plausible/high; missing deniability = plausible), [4:7] valence, [7:14] target_type | nothing |
| Node | joint_rater_edges.py:91 `node_map` | the edge's target name -> one of 610 nodes (603 proposed + 7 other:<type>) | Opus inventory (section 2) |
| Relation | :179 | 87,806 distinct own-edge phrases (LH + MHS) -> ModernBERT-large mean-pooled at 32 tokens -> PCA to 128, fitted on the MHS phrases | nothing |
| h_e | joint.py:137 `edge_h` | node Embedding(611,32) + Linear(128,32) on rel + Linear(14,32) on cat, tanh -> (32) | votes |
| Edge weight w(h_e) | joint.py:116 | Linear(32,1) | votes |
| Edge gating by the rater | joint.py:118 `M` | Linear(32,d_z); factor exp(clamp(z.M h, -3, 3)) | votes |
| Dimensions | joint.py:121 `a`, :124 `N` | Linear(16,1); Linear(16,d_z) | votes |
| Rater axis z_j | joint.py:161 `rater_z` | eps_z (7912,d_z) + A (52->d_z) on demographics; prior precision lam_z 300 | votes |
| Rater threshold b_j | joint.py:169 `rater_b` | eps_b (7912) + c (52->1); lam_b 10 | votes |
| Items | joint.py:133-134, :271 `item_logp`, cuts :46 | hatespeech (3 levels; yes = 2, "unclear" counts as no) and 9 five-level items: sentiment, respect, insult, humiliate, status, dehumanize, violence, genocide, attack_defend. Item weights: hate 1.0, each other 0.5/9 | votes |
| Comment draw | joint.py:275 `comment_s`, :290 | s_i = softplus(Linear(16,1)(x_i)), integrated by 20-node Gauss-Hermite over all of a comment's ratings and items | votes |
| Text residual | joint.py:132 | MLP 1024 -> 64 -> 1 on frozen ModernBERT-large mean-pooled at 512 tokens; or, in finetune_residual.py, the graph-heads control encoder's states | votes |
| Fit | joint_rater_edges.py:382 | Adam, globals 3e-3, offsets 9e-3; up to 40 epochs, patience 6, early stop on validation vote NLL; 70/10/20 split by comment, test comments with 3+ raters, seeds 0-4 | |
| Metric | :345 `evaluate` | vote NLL per rating (the comment's votes together), rating AUC, item NLL, Spearman with the published severity | |

Headline numbers (report/joint-rater-edges.md, report/one-graph-many-readers.md; five seeds, vote NLL):

| Arm | MHS |
|---|---|
| booster on the 45 columns + leak-free severity | 0.412 |
| rater_scalar+comment (the graph-only headline: d_z 1, the comment draw) | 0.390 |
| rater_scalar+text+comment | 0.358 |
| ft_text_only+comment (the fine-tuned encoder alone) | 0.362 |
| ft_text+comment (the graph beside the fine-tuned encoder) | 0.351 |
| no_edges / hard_edges (no comment draw) | 0.474 / 0.457 |

Things to judge in this section:

- **Is the graph fully used?** Three things the drawn graph carries never reach u_ij: the speakers and their roles
  (used only to decide which edges are "own"), the alternate readings (only a 0/1 flag), and the edges past ten
  (one comment). Non-own edges (quoted, reported) are dropped altogether. The context_notes (term, means) never
  enter; the residuals say they should (the slur cells, report/residuals.md section 3).
- **The rater's reading of an edge is one scalar.** exp(z_j . M h_e) with d_z 1 scales each edge's weight by a
  factor the rater's axis sets. Measured worth: +0.002 to +0.006 nats over the Matchbox form on MHS
  (report/prior-art.md section 4), small beside the edges themselves (+0.035 to +0.066). The precedent arms of
  2026-12-30 add the same comparison on D3CODE and Wikipedia Talk (report/prior-art.md, "The precedent arms").
- **No intercept of its own.** The docstring writes b_0; the intercept is a's bias, identified against the free
  cutpoints only by the 1e-4 L2. Harmless for the numbers; worth making explicit.

## 2. The labeling pipeline

```
post --(experiments/exp2_graph.py v8 prompt, Opus 5.5, pack 6, subscription or batch lane)--> graph JSON per post
     --(graph_features.py:52)--> 45 flat columns
     --(outputs/graphs/edges.parquet)--> node inventory (node_inventory.py) -> 610 / 950 nodes
                                      -> canonical relations (relation_inventory.py) -> 439 relations, 56 families
post + its first 10 v8 own edges --(network_labels.py, v2-network)--> topics, predicates, stance, voice
```

| Stage | Code | Output, counts | Read by |
|---|---|---|---|
| v8 graph | exp2_graph.py:34-157 (SYSTEM, EDGE, DIMS, SCHEMA); corpus variants swap one paragraph (mhs_graph.py:29, d3code_graph.py:23, wikitalk_graph.py:31) | per post: speakers (author / quoted / sharer), audience, form, edges (source, relation phrase, target, target_type of 7, stated, deniability, valence), alternate_readings, dimensions, context_notes, description, confidence. Latent Hatred 21,480; MHS 39,565; D3CODE 4,554; Wikipedia Talk 19,991 | everything |
| Routing | route_round.py, routed_loop.py; dqp draw and calibrate | ModernBERT-large predictor of the 45 columns (3.82 of 45 wrong on holdout) picks what to graph next. Dormant: LH and MHS fully graphed; D3CODE and Wikipedia Talk were plain campaigns | the campaign order only |
| Edge table | outputs/graphs/edges.parquet (LH + MHS, 136,510 rows), edges_all.parquet (+ D3CODE, re-graphs; 156,725) | written on 2026-12-24 by a pass run inline and never committed; now experiments/graph_tables.py, whose rebuild matches both tables row for row (136,510 edges, 93,342 notes) | joint data, inventories |
| Node inventory | node_inventory.py: propose :117, map :160, export :169, map_all :250, extend :260 | 603 proposed names in 7 types; extended to 950 on 2026-12-27 | the joint model (610 of them), word graph |
| Canonical relations | relation_inventory.py: propose :200, map :328, export :400 | 105,155 phrases -> 439 relations, 56 families; recheck agreement 0.81 / 0.86 | relation_joint.py and probes; not the headline model |
| Network labels | network_labels.py (prompt :56-98, schema :108-118); given the post and its first 10 v8 own edges | topics (name, type, node, implied, verbatim words), predicates (relation, 1-2 topic args, words, modifier words, carriage, deniability, device of 7), stance per topic (from predicates, edges accounted for), voice. MHS 39,565 + 2,000 blind; LH 20,382 + 2,000 blind; none for D3CODE or Wikipedia Talk | **only as training targets** for encoder-side heads (encoder_probes, graph_heads, graph_heads_lh, graph_export); no model reads them as input |

Agreement and floors: two drawings of a post differ on 3.3 of 45 flat columns (pilot-floor.md, 3,000 re-graphs);
network labels given against blind, topic F1 0.82, predicate F1 0.61-0.65 (the edges steer the labeling).

Things to judge in this section:

- **The two graphs.** Every post in MHS and Latent Hatred now has two drawings: the v8 graph (edges between named
  nodes, read by the joint model) and the network labels (topics and predicates anchored to words, read by nothing
  at test time). The labeling plan turns on which of the two is the graph going forward, or whether the network is
  the word-level layer under the v8 stance layer (the design note in NEXT.md, "Graph heads inside the encoder").
- **The word layer already exists.** The residual misses (a slur in a friendly post, profanity with no hostile
  act) are the word the graph does not draw. The context_notes carry the term for most of them, and the network
  labels carry the verbatim words of each topic and predicate with a device field (coded_term among its values).
  Neither enters the joint model.

## 3. The encoder-side architectures

Backbone throughout: ModernBERT-large, 28 layers, d 1024, 16 heads; state 0 is the embeddings, 1-28 the layers, 29 the
final norm. max_length MHS 192, LH 128.

### 3.1 Graph heads inside the encoder (experiments/graph_heads.py; report/graph-heads.md)

```
tokens -> ModernBERT (tuned from layer 14, lr 1e-5) -> states at layers 17 and 29
   aux heads on the states:  tags (topic / predicate / modifier, 3 sigmoids)   <- network labels' words
                             node (span mean -> CE over 243 frequent node strings)
                             arcs (biaffine, d 128, -log gold mass)             <- predicate -> argument / modifier words
                             relation (span mean, InfoNCE against raw e5 phrase vectors, tau 0.05)
                             attributes (carriage, deniability, device, valence; CE)
   vote path:  mean of final states -> JointModel.text   (BASE: rater_scalar+comment with no edges and x zeroed)
   loss = votes + lambda x (1.0 at layer 29, 0.5 at layer 17) x the five terms
   read arms (not run to completion): every token a candidate edge, gate = sigmoid(predicate tag) -> JointModel edges
```

Results (MHS, vote NLL): control 0.3620, lambda 0.1 0.3614 (paired -0.0006 [-0.0014, +0.0001]), 0.3 0.3633, 1.0
0.3658. Latent Hatred macro-F1: control 77.1, aux 1.0 78.5 (+1.35 [+0.39, +2.36], per seed +4.2 / -0.6 / +0.5), read
78.4. The heads buy nothing on MHS and a noisy point on Latent Hatred.

The heads are trained on span means and applied per token (graph_heads.py:157 and graph_export): a train-and-apply
mismatch to fix before the read arms mean anything.

### 3.2 Word-to-graph parser with a reviewer query (src/ihl/wordgraph.py, experiments/word_graph.py; report/word-graph.md)

```
frozen final-norm token states (1024) -> LN + Linear 256, plus 7 learned implied-topic slots (one per target type)
   -> 2-layer Transformer (4 heads)
   -> per position: topic gate, node link (610 nodes, e5 name embeddings), relation gate, rho (128, e5-PCA space),
      valence (3), carriage (4), arc (P x P)
   -> edge features [h, ctx, rho, val, car] -> MLP 32, gated by sigmoid(relation gate)
   -> JointModel.edges (joint.py:145): u_ij = sum_i gate_i w(h_i) exp(z_j . M h_i) + a.x + z_j . N x + b_j
graph loss (wordgraph.py:133), weight lambda: node (noisy-OR BCE against the comment's Opus nodes)
   + edge (-logsumexp over positions of phrase, valence, carriage and arc-to-node terms) + 0.2 x lexical
supervision: the v8 graph's own edges (not the network labels)
```

Results (MHS, vote NLL): text 0.3744; v1 at lambda 0.1 0.3611 (-0.0133, every seed); words 0.3609; tree 0.3587;
chart 0.3597; Opus graph + text 0.3582.

### 3.3 The CYK chart arm (src/ihl/wordstruct.py:209 ChartParser)

This is the 2026-12-28 review item ("my CYK style attention loss and interpretation").

What it is, precisely:

- **Labels**: six span labels, T topic, R relation, P predication (a relation with its arguments), C compound
  (several predications), S stance (hedge, irony, intensity), O other (wordstruct.py:112).
- **Grammar**: 32 allowed binary rules (:114): P from R/T/P/O/S combinations, C from P/C/O/S, and T/R/S/O close over
  themselves; width-1 preterminals only T, R, S, O. Learned masked rule weights (6,6,6) and root weights (6).
- **Span scores**: bilinear start . end / 8 + bias per label, S (B, n, n, 6), d_span 64 (:235).
- **Inside and marginals**: cky_inside (:125); span marginals by autograd of log Z, bucketed by length up to 256
  (:144). Brute-force checks in tests/test_wordstruct.py.
- **Readout into the parser** (:243): topic gate = logit of the T preterminal marginal; relation gate = logit of the
  R marginal; the word-to-word arc is log(expected number of P spans covering both words + 1e-4); one
  structured-attention step. The 7 implied slots sit outside the grammar with free arcs.
- **Loss: there are no span-label targets.** T/R/P/C/S/O are latent. The only signals are the vote NLL and the
  same weak graph loss as v1 (lambda 0.1) through the T and R gates and the P-derived arcs. C, S and O enter only
  through the partition function. It is not an attention loss: nothing supervises any attention head.
- **Parse readout**: cky_viterbi (:174) in `word_graph.py show` only.

What it learned (report/word-graph.md, "The grammar arms"): no grammar. Group words are marked T, most others S or O;
74-100% of the edge mass goes to the implied slots (seed 0: slot share 0.999, lexical share 0.0002, 5.26 relation
gates per comment against 2.26 Opus edges). Its NLL is within noise of the word control (-0.0012 [-0.0028,
+0.0004]) at 182 minutes a seed. The tree arm (matrix-tree, :62) is slightly better than the word control (-0.0022
[-0.0036, -0.0006]) but its best parses are stars; the report reads the gain as normalization.

The decision: the chart has nothing to learn the labels from, and the implied slots let it route around the words.
NEXT.md lists the fixes, none run: restrict the slots to implied edges; supervise preterminals with the network
labels' words (now available for all of MHS); P as the smallest predicate span; a lexicon teacher. With network
labels the T/R preterminals and the P spans have gold, so the chart can be trained as a supervised parser first
and only then asked to serve the vote. Whether that is the direction is the call to make.

### 3.4 Attention: probes, LISA, an MLP over the attention (experiments/encoder_probes.py, encoder_ceiling.py; report/encoder-probes.md)

The 2026-12-28 question was whether to put "an MLP over the KV matrix that outputs an entity-relation graph,
evaluated at every layer against the labeled graph", and how Strubell's LISA does it. What was measured:

- **Panel A, biaffine probe on the states**, every layer, trained on the network labels' predicate-to-argument
  arcs: arg hit peaks at 0.760 at layer 17, modifier at 0.649 at layer 21. Tags 0.77 / 0.73 / 0.51.
- **Panel C, an MLP over the 16 heads' pre-softmax logits at (i, j) and (j, i)**: this is the "MLP over attention"
  probe. Arg hit 0.719 at layer 17, below the biaffine on the states. The best single untrained head (layer 17
  head 7) reaches 0.481 against a mean head of 0.20 and chance 0.19.
- **Panel B, the LISA question as a ceiling**: LISA (Strubell et al. 2018) trains one head to attend to each
  token's syntactic parent. Here the gold arcs were injected into layer 16 head 7 on predicate and modifier rows
  (encoder_ceiling.py:63) and the encoder fine-tuned on the votes. Gold attention made the votes slightly worse
  (+0.0023 [+0.0008, +0.0037]), the same as uniform rows (+0.0027). No trained LISA head was built.
- Consequence recorded in NEXT.md: the attention variant is dropped; the biaffine on states is the arc head.

So the structure is readable from the states at the middle layers, less so from the attention logits, and handing
the model the gold routing does not help the vote. An MLP over attention is the weaker of the two readouts measured.

### 3.5 Soft-graph export (experiments/graph_export.py)

The graph heads trained on graph losses alone (MHS + LH network labels), then applied to a new corpus: per post
1,060 numbers (tag sums and maxima, gate-weighted attribute means and maxima, the mean relation vector). On White
(de Gibert) the export beats a text booster by 6.1 macro-F1 [+2.1, +10.2]; on D3CODE it is level with an embedding
(0.530 against 0.532) and behind the Opus graph (0.506). Two cautions: White leaks across splits (829 of 1,071 test
sentences share a forum post with train or validation) and there is no in-domain fine-tune control.

## 4. Decisions for the review

1. **Which graph is the graph.** v8 edges (read by the joint model, every result) or the network labels (word-
   anchored, read by nothing at test time), or the network as the word layer under the v8 stance layer. This
   fixes the schema for any new corpus (the gate in NEXT.md, "Datasets to capture").
2. **The word-use edge**: a new v8 edge kind (NEXT.md, "The word-use edge") or derived from what is drawn (the
   context_notes term and the network labels' words and device). The second costs no labels; see the labeling plan.
3. **The chart arm**: supervise its preterminals and P spans with the network labels and train it as a parser
   first, or drop it. Likewise the tree arm.
4. **Attention**: confirm the drop of the attention variant (3.4), or name what a trained LISA head would test that
   the ceiling did not.
5. **Graph heads**: fix the span-and-token mismatch and run the read arms once, or stop the line on MHS.
6. **The 950-node map**: refit the MHS headline on it (a rebuild of mhs_data.pt now pulls it in silently) or pin
   the 610-node map.
7. **One phrase space**: the joint model reads relations in ModernBERT-PCA128, the graph heads in raw e5, the word
   graph in e5-PCA128. Pick one.

## 5. Inconsistencies found in the trace

To fix regardless of the decisions:

- No script wrote outputs/graphs/edges.parquet or context_notes.parquet, the root table of the joint model and
  both inventories. Resolved 2026-12-31: the pass was run inline on 2026-12-24 (one pass over every graph of
  record of Latent Hatred and MHS, the first graph of an id kept) and never committed. It is now
  experiments/graph_tables.py; `check` rebuilds both tables into a scratch folder and they are identical to the
  tables on disk, row for row. The tables cover Latent Hatred and MHS only; D3CODE and Wikipedia Talk are read from
  their graph JSON by their own drivers.
- A rebuild of mhs_data.pt would change the node map from 610 to 950 nodes (node_map loads extended.json, made
  after the data). The reports say 610; NEXT.md's word-graph design says 637; word-graph.md says 950 with nine
  other buckets (the code has seven, and 340 new names, not 341).
- NEXT.md item 1a calls M = 0 "the Matchbox form"; the code calls the linear form z . P sum_e h_e "matchbox+comment"
  and M = 0 "axis_x_only+comment". The code's naming is the right one (Matchbox's item trait is linear in the item
  features); NEXT.md corrected on 2026-12-30.
- The joint_rater_edges.json summary block is stale (no text_only+comment, no precedent arms).
- graph_heads.py says six graph terms; there are five. graph-heads.md's reproduce line omits aux01. NEXT.md still
  lists lambda 0.1 and 0.3 as to do.
- NEXT.md's graph-heads design differs from the code in six places: B/I tags against three sigmoids, the node target
  (950-node memory against CE over 243 strings), arcs (topic-to-topic against predicate-to-argument with the two
  args merged), layers (15-19 and top against 17 and 29), no warm-up, and the LH loss (crowd probit against binary
  BCE).
- encoder-probes.md calls Panel B "a LISA-style head"; it is the injected-attention ceiling. Node strings 242
  against 243; chance 0.188 against 0.190.
- word_graph.py and word-graph.md say the 45 graph features are zeroed; what is zeroed is the 16 x columns.
- Latent Hatred's network labels were run although NEXT.md gates them on the MHS round showing benefit; no NEXT.md
  entry records the run.
- Count drift: graph_v8_test holds 3,985 files against 4,079 posts all graphed; the README scores "3,985 graphed
  posts"; Wikipedia Talk 19,991 written as 20,000; routed_rounds.json holds 33 rounds against 35 claimed;
  labeling-progress.md gives two training counts (52,600 and 58,355) for one refit; lh_edges_query.py says 3,985
  test posts where the JSON has 4,079.
- tasks/latent_hatred_implicit.family.json says prompt v3-graph and the batch lane; the graphs are v8 and mostly
  from the subscription lane.
- Memory and one note say the tree and chart arms are level with the control; the tree arm is below the word
  control with an interval excluding zero.

## 6. Where the encoder sits in the graph-and-reader model (2026-12-31)

The question raised on 2026-12-31: how a BERT embedding fits into a model of static entity and relation embeddings
that a rater embedding reads. The answer for the model every headline number comes from is that the encoder
touches the graph at one place only, and otherwise sits beside it.

| Piece of the proposed picture | What the joint model has now | Encoder involved? |
|---|---|---|
| A static embedding for every entity | node Embedding(611, 32), learned from the votes, random start (joint.py:111) | no |
| A static embedding for every relation | the relation phrase Opus wrote (87,806 distinct), frozen ModernBERT-large mean-pooled at 32 tokens, PCA 128, then Linear(128, 32) (joint.py:112) | yes, frozen, on Opus's words, not the post's |
| The edge | h_e = tanh(node + relation + categories), one 32-vector per edge (joint.py:137) | through the relation only |
| A rater embedding built from rater features | z_j = eps_z + A d_j (52 survey columns); b_j likewise (the Matchbox form, arm 1a, is the same idea read linearly) | no |
| The rater read against the graph | each edge's weight w(h_e) scaled by exp(z_j . M h_e): one scalar per rater per edge | no |
| A traversal of the graph | none: the edges are summed independently; an edge never sees another edge (the chain politician -> helps kill -> group is three separate terms) | no |
| The post's own words | a separate scalar: mean-pooled ModernBERT (frozen, or fine-tuned in ft_text) -> MLP -> added to u; it never touches the edges or the rater | yes, beside the graph |

So at test time the graph comes from Opus, not from the encoder. The encoder-side lines (section 3) are the attempts
to make the encoder produce the graph: the word-to-graph parser (3.2) is the "transformer after the final
embedding" with the graph as a weak auxiliary (lambda 0.1, set-level targets, trained jointly with the votes from the
first step); the graph heads (3.1) fine-tune the encoder with auxiliary graph losses, which cost NLL in proportion to
their weight. Neither was trained graph first. The staged version (graph as the only target with the encoder frozen,
then the reader added, then the encoder unfrozen) had not been run; section 8 builds it.

Why not fine-tune everything at once: it was done twice. ft_text fine-tunes the encoder on the votes alone (0.362
alone, 0.351 beside the graph). The graph heads fine-tune it on votes plus graph losses (0.3614 at lambda 0.1,
0.3658 at lambda 1.0, against 0.3620 with no graph loss). Joint training from the start lets the votes, about 135k
ratings, drown the graph; the staged order gives the graph its own optimum first and asks the votes to move it only
as far as they need.

## 7. The sign of the pool weight (2026-12-31)

The worked figure's MHS comment (section 8 of report/residuals.md; 547 of 786 raters say hate) shows an edge wishing
a group killed at a pool weight of -0.108 and a supportive edge toward a politician in the same post at -0.193. The
labels and the graph are not the fault: the raters called it hate, and the graph drew the edge stated, hostile, at
a protected group. The fault is the weight. Read off the reference fit (rater_scalar+comment, the five seeds
averaged; scratchpad script, numbers below):

- 41% of the 19,532 hostile own edges at protected groups carry w < 0; 44% with the node term removed from h_e, so
  the relation phrase does not rescue them.
- Edges whose relation names killing, shooting, burning, deporting or the like (952 of them) average w 0.097,
  below the other hostile edges at protected groups (0.119). The relation embedding carries no usable severity.
- The node sets the sign. Mean w of hostile edges by node runs from +0.64 (gay men), +0.57 (people with
  intellectual disabilities), +0.45 (gay people) down to -0.18 (immigrants), -0.20 (refugees), -0.26 (Hispanic
  immigrants), -0.32 (Indian Muslims); Palestinians -0.12.
- Supportive edges are negative almost everywhere (94% at protected groups), which is what the pool weight should
  do on average and what it should not do for praise that serves a hostile act.

What the weight is: a partial effect, beside the dimensions a . x (harm pathway, mobilization, political extremism
and the rest, which carry +1.04 of the figure comment's utility) and the comment draw. A negative w on a hostile edge
says the model's other terms already over-predict comments with edges at that node, not that the edge lowers hate.
That makes the per-edge reading of the waterfall wrong for a human even when the total is right (0.80 and 0.51 for
the two raters shown). Either the weight has to be made readable, or the waterfall should not present it as the
edge's contribution.

The arms (experiments/joint_rater_edges.py, logs/signed_arms.sh; five seeds, checkpoints saved):

| Arm | What changes |
|---|---|
| signed+comment | hostile edges at softplus(w) >= 0, supportive at -softplus(w) <= 0, neutral free |
| signed_hostile+comment | hostile edges non-negative, the rest free |
| nonode+comment | w reads the relation and categories only; the node enters through the rater's factor |
| signed_nonode+comment | both |
| ctx+comment | one attention step (4 heads) among a comment's edges before w and M read them: the first traversal |
| ctx_signed_hostile+comment | the same, hostile edges non-negative |

The last two follow the supportive-edge audit (report/residuals.md section 10): the graph's literal readings are
right (8 of 596 supportive edges in posts rated hate flip valence), but 40% of those edges are sincere support that
serves a hostile act toward another group (9% in posts rated not hate), and the pool weighs them at -0.20, no
better than literal support. An edge that cannot see the other edges cannot tell the two apart.

Two more arms after these: dims_out+comment takes the five comment-level harm dimensions (harm pathway, its mildest
value, political extremism, empathy stance, mobilization) out of x, so the edges must carry the severity a . x held;
dims_out_signed_hostile+comment adds the hostile sign.

Results (five seeds; vote NLL paired against rater_scalar+comment 0.3899, pooled bootstrap; weights averaged over the
seeds; "in service" are the 240 supportive edges the audit read as serving a hostile act; the last column is the
figure comment's four edges: the supportive edge at the politician, the wish that Palestinians be killed, the threat
to kill Muslims, the profanity at Muslims):

| Arm | Vote NLL | Paired | Hostile at protected, w < 0 | Violent / other hostile | Node sd | Supportive in service / literal | Figure comment |
|---|---|---|---|---|---|---|---|
| reference | 0.3899 | | 0.41 | 0.10 / 0.12 | 0.21 | -0.21 / -0.14 | -0.28, +0.02, +0.29, +0.47 |
| signed | 0.3946 | +0.0047 [+0.0028, +0.0065] | 0 | 0.35 / 0.40 | 0.13 | -0.43 / -0.45 | -0.39, +0.35, +0.46, +0.69 |
| signed_hostile | 0.3934 | +0.0035 [+0.0019, +0.0050] | 0 | 0.43 / 0.46 | 0.12 | -0.50 / -0.29 | -0.81, +0.39, +0.48, +0.65 |
| nonode | 0.3909 | +0.0010 [-0.0005, +0.0025] | 0.39 | 0.11 / 0.13 | 0.14 | -0.25 / -0.18 | -0.43, +0.08, +0.26, +0.45 |
| signed_nonode | 0.3932 | +0.0033 [+0.0015, +0.0051] | 0 | 0.31 / 0.37 | 0.10 | -0.40 / -0.40 | -0.38, +0.33, +0.53, +0.71 |
| ctx | 0.3894 | -0.0005 [-0.0023, +0.0012] | 0.35 | 0.14 / 0.18 | 0.20 | -0.20 / -0.14 | -0.49, +0.16, +0.19, +0.33 |
| ctx_signed_hostile | 0.3941 | +0.0042 [+0.0024, +0.0059] | 0 | 0.48 / 0.56 | 0.18 | -0.44 / -0.31 | -0.47, +0.46, +0.61, +0.71 |
| dims_out | 0.3953 | +0.0054 [+0.0040, +0.0069] | 0.23 | 0.33 / 0.25 | 0.21 | -0.28 / -0.26 | -0.45, +0.29, +0.61, +0.47 |
| dims_out_signed_hostile | 0.3980 | +0.0081 [+0.0062, +0.0099] | 0 | 0.52 / 0.49 | 0.12 | -0.57 / -0.50 | -0.78, +0.51, +0.64, +0.65 |

(The figure's -0.108 for the Palestinians edge is seed 0 alone; over five seeds the reference gives it +0.02.)

Reading:

1. A sign constraint buys a readable sign at 0.003 to 0.005 nats and moves the problem rather than solving it: the
   supportive edges absorb what the hostile edges gain (the politician edge goes from -0.28 to -0.81 under
   signed_hostile), and violent edges stay below the other hostile edges.
2. Taking the node out of the weight is free (+0.0010, inside noise) and shrinks the spread between groups by a
   third (node sd 0.21 to 0.14; immigrants -0.18 to -0.03, Palestinians -0.12 to -0.04). It does not fix the sign.
3. One attention step among the edges is free (-0.0005) and does not separate support that serves a hostile act
   from literal support: the model has no signal telling it which is which.
4. Taking the comment-level harm dimensions out is the only change that puts severity on the edge: violent hostile
   edges rise above the other hostile edges (0.33 against 0.25, the first arm where they do) and the negative share
   halves (0.41 to 0.23). It costs 0.0054 nats: the dimensions carry information the edges, as drawn, cannot. This
   is the diagnosis confirmed: the edge weight is a residual of a severity the reviewer wrote per comment.

What would make the weights readable without a cost: the severity written per edge rather than per comment (the
five dimensions, or at least harm pathway and mobilization, for each own edge), and a link from a supportive edge to
the hostile act it serves (the audit's reading, section 10 of report/residuals.md). Both are reviewer labels the
graph does not carry today; either could be drawn in a second pass over the saved graphs, as the audit was (about
$0.006 a post at the audit's rate with the graph given, so about $250 for all of MHS), or predicted by the decoder of
section 8 once it is trained on them. Until then the waterfall should show the edges' sum beside a . x and not
present a single edge's w as that edge's contribution.

The cleaner fix needs the severity of the act on the edge itself, not on the comment: either the canonical relation
families (439 relations in 56 families, with "violence", "exclusion and removal" and "dehumanization and
demonization" among them; outputs/graphs/edges_relations.parquet) as a monotone input, or the MHS items themselves
(violence, genocide, dehumanize are already rated per comment, and at present all ten items read one utility) given
item-specific edge loadings so the violence item can teach the weight what a call for killing is. The second needs
no labels. An audit of supportive edges in posts the crowd rates hate (is the praise literal, ironic, or in service
of a hostile act) is running (report/residuals.md, section 10).

### Severity on the edge, fitted (2027-01-01)

The pass (experiments/edge_severity.py, prompt v1-edge-severity): Opus reads each MHS post with its drawn own edges
(first ten, the joint slot order) and writes, per edge, the v8 harm pathway and mobilization scoped to that edge's
act, the violence in it (none, wished, called for, threatened, celebrated), and for each supportive edge the hostile
edge it serves, if any. All 38,740 posts with an own edge (85,359 edges), $209.90 notional ($5.42 per 1,000 posts;
the 200-post pilot $1.24). Checks against the reviewer's comment-level dimensions, where the maximum over a post's
edges should equal the post's value: harm pathway Spearman 0.889, exact 0.878; mobilization 0.701, exact 0.928 (the
pilot 0.861 / 0.855 and 0.716 / 0.925). The serves link: 42% of supportive edges in posts rated hate (3+ raters,
yes share 0.6 or more) serve a hostile edge, 10% in posts rated 0.2 or less (the audit: 40% and 9%); no link points
at a non-hostile edge or leaves a non-supportive one. Of the hostile edges, 7% carry violence and 8% a harm of
endorsing violence or worse.

The arms append to edge_cat a labeled flag and one-hots of harm (6), mobilization (3) and violence (5)
(joint_rater_edges.py configs edge_sev*). edge_sev_serves adds, on a supportive edge that serves a hostile edge, a
flag and the served act's harm (one-hot, 6): a flag rather than the served edge's h added to the supportive edge,
so the edges stay a sum and the served edge's own term is not counted twice. Five seeds, paired against the
reference as above.

| Arm | Vote NLL | Paired vs reference | Hostile at protected, w < 0 | ... at harm endorses violence or worse | w by labeled violence: none / wished / called for / threatened | Supportive serving / not | Figure comment |
|---|---|---|---|---|---|---|---|
| reference | 0.3899 | | 0.41 | 0.43 | 0.12 / 0.06 / 0.06 / 0.07 | -0.23 / -0.29 | -0.28, +0.02, +0.29, +0.47 |
| dims_out | 0.3953 | +0.0054 [+0.0040, +0.0069] | 0.23 | 0.09 | 0.25 / 0.32 / 0.32 / 0.32 | -0.32 / -0.40 | -0.45, +0.29, +0.61, +0.47 |
| edge_sev | 0.3885 | -0.0014 [-0.0027, -0.0001] | 0.38 | 0.35 | 0.14 / 0.13 / 0.12 / 0.12 | -0.21 / -0.27 | -0.25, +0.08, +0.30, +0.33 |
| edge_sev_dims_out | 0.3917 | +0.0018 [+0.0001, +0.0034] | 0.21 | 0.03 | 0.25 / 0.49 / 0.43 / 0.47 | -0.25 / -0.40 | -0.18, +0.45, +0.68, +0.48 |
| edge_sev_serves | 0.3895 | -0.0004 [-0.0017, +0.0009] | 0.38 | 0.34 | 0.16 / 0.15 / 0.15 / 0.13 | -0.20 / -0.32 | -0.21, +0.21, +0.32, +0.53 |

(Weights averaged over the five seeds; hostile edges at protected groups; "serving" the 7,984 supportive edges'
labeled serves link, all posts. edge_sev_dims_out against dims_out: -0.0036 [-0.0051, -0.0023], every seed.)

Reading:

1. With the comment-level dimensions kept, the per-edge severity helps the votes a little (-0.0014, the interval
   just clear of zero) and changes nothing a reader sees: the dimensions still take the severity, and edges with a
   wished, called-for or threatened killing still weigh less than edges with none.
2. With the dimensions out, the edges carry it and read right: violent edges weigh about twice the non-violent
   (0.43 to 0.49 against 0.25), the weight rises with the labeled harm (none -0.24, demeaning 0.25, endorsing
   violence 0.44, threat 0.48), and the share of grave-harm hostile edges at protected groups with a negative weight
   falls from 43% to 3%. In the figure comment the wish that Palestinians be killed goes from +0.02 to +0.45 and the
   threat to kill Muslims is the largest term. The per-edge severity recovers two thirds of what removing the
   dimensions cost (-0.0036 against dims_out, every seed); the rest, +0.0018 against the reference, is what the
   comment-level reading still knows that the edges as drawn do not (the interval's lower end is +0.0001).
3. The serves flag buys no NLL (+0.0010 [-0.0004, +0.0023] against edge_sev) and narrows the gap between serving and
   literal support without closing it: supportive edges that serve a hostile act are still weighed against hate. On
   this pool the praise of the figure comment's politician stays below zero in every arm (-0.18 at best). Whether
   that is the raters (the supportive edge toward a person read on its own terms) or the flag's form (a one-hot on
   an edge the rest of h still marks supportive) the fits do not separate.

So the readable model is edge_sev_dims_out: each edge's weight now ranks by the act it describes, at 0.0018 nats per
vote against the reference. The severity is a reviewer label today; the decoder of section 8 is where it would move
to a local head.

## 8. The graph decoder, staged (2026-12-31)

Built in report/graph-decoder.md (src/ihl/graphdecoder.py, experiments/graph_decoder.py): the "transformer after the
final embedding" of section 6, trained graph first.

```
tokens -> ModernBERT-large (frozen in A-C; top layers from 20 unfrozen in D) -> final-norm states (1024)
  -> LN + Linear 384 -> 2-layer Transformer (6 heads) -> per token:
       tags (topic / predicate / modifier)     node link (610 nodes; memory from the backbone's input embeddings
       arcs (biaffine: arg, mod)               of each node name + a free offset)
       relation vector (InfoNCE, the joint model's PCA-128 phrase space)
       valence, target type, carriage of the linked v8 edge; device of the predicate
  stage A  graph loss only, against the MHS network labels' words and, through their stance links, the v8 own edges
  stage B  decoder frozen; every word an edge gated by its predicate tag -> JointModel (rater_scalar+comment reader,
           word-only); votes only
  stage C  decoder unfrozen (lr 1e-4), stage-A loss kept at lambda 0.1          (configured, not run)
  stage D  C plus backbone layers 20-28 unfrozen (lr 1e-5)                       (configured, not run)
  stage A2 the ER decoder (section 9): span-pooled entity embeddings and pair embeddings r_ps (d 128) anchored to
           the 422 canonical relations and 58 families; heads on r_ps; graph loss only
  stage B2 A2 frozen; the rater's embedding as the query of 4 attention heads over the r_ps -> JointModel; votes only
  stage C2 B2 with the decoder unfrozen (lr 1e-4), A2 loss kept at lambda 0.1 (supersedes C; backbone frozen)
```

Results: stage A (five seeds) beats the frozen final-state probes by 2 to 5 points on tags and arcs and matches or
beats the best layer's probe (topic tags 0.775, argument arcs 0.767 against 0.760 at layer 17); it learns valence
(0.787 against a majority of 0.697) and target type (0.587 against 0.325), not carriage (at the majority), and
retrieves relations poorly in the joint model's phrase space (top-10 0.10 among 12k phrases). Stage B, five
seeds: 0.3701, level with the votes-only parser wg_l0 (0.3708), 0.004 ahead of frozen text (0.3744), 0.009 behind the
parsers trained on votes and graph together (wg_l01 0.3611, words_l01 0.3609): the case for stage C. The ER decoder
(2027-01-01, report/graph-decoder.md): A2 names the canonical relation top-1 0.20 / top-5 0.46 of 422 and the family
0.38 / 0.77 of 58; B2 0.3690 (level with B and wg_l0, paired); C2 0.3662 (-0.0028 [-0.0048, -0.0011] on B2, still
+0.0051 [+0.0028, +0.0073] behind wg_l01) with every graph head at or above its A2 score; pair embeddings trained
without severity carry per-edge harm and violence better than the backbone's states for the same spans (macro F1
0.488 against 0.429, 0.384 against 0.341), mobilization not.

The graph-field ledger. What each piece reads (R, as input at training or test time), predicts (P, as a target) or
leaves unread (-). It extends the table of section 1 ("Is the graph fully used?") and is to be updated as the
architecture changes.

| v8 or label field | Joint model (current headline) | Word-use edge (experiments/word_use_edge.py) | Graph decoder, stage A | ER decoder, A2 (B2/C2 read r_ps only) |
|---|---|---|---|---|
| own edges: relation phrase | R (ModernBERT PCA-128 of the phrase) | - (zero relation vector) | P (relation vector per predicate word; weak) | P (canonical relation and family from a static table, top-5 0.46 / 0.77) |
| own edges: target | R (node, 610) | R (the group the note names, as a node) | P (node link at topic words) | P (entity node per span) |
| own edges: carriage, deniability | R | - (set stated) | P (at the majority: not learned) | P (carriage at the majority: not learned) |
| own edges: valence | R | R (the use: hostile, friendly, neutral, quoted) | P | P |
| own edges: target type | R | R (from the group) | P | P |
| non-own edges (quoted, reported) | - (dropped) | - | - | - |
| speakers and roles | indirect (which edges are own) | - | - | - |
| edge source (who acts) | indirect (own or not) | - | - (in-group topics such as "we" are predicted as topics) | - |
| dimensions (5 ordinals, overtness) | R (in x) | - | - (stage B is word-only: x constant) | - (word-only; per-edge harm, mobilization, violence predicted instead) |
| community_function, rhetorical_frame | - | - | - | - |
| form, confidence | R (in x) | - | - | - |
| alternate_readings | flag only | - | - | - |
| context_notes (term, means) | - | R (class from the term, group from the meaning) | - | - |
| description, audience | - | - | - | - |
| network labels: topics and their words | - | R (the node map for the group) | P (topic tags, node) | P (spans, pooled to one entity embedding) |
| network labels: predicates, words, args | - | - | P (predicate tags, argument arcs) | P (spans; exists = argument, per pair) |
| network labels: modifiers | - | - | P (modifier tags, modifier arcs) | P (stage-A heads kept) |
| network labels: carriage, deniability, device | - | - | P (device; carriage through the v8 edge) | P (stage-A heads kept) |
| network labels: stance | - | R (the use of the word) | used to build targets (links each predicate to the v8 edge it accounts for) | used to build targets (pair -> v8 edge -> severity) |
| network labels: voice (own or quoted), unmatched_edges, implied topics | - | - | - (implied topics have no words to anchor) | - |

New with the ER decoder (2027-01-01): per-edge severity (data/exp2/edge_severity: harm, mobilization, violence)
enters as a pair-level target, and the relation is named from a closed table rather than retrieved from the open
phrase set. The serves link (a score between two pairs) was not built. Open by this ledger: the non-own edges, the speakers, the free-text fields and the voice are read by nothing; the
carriage is the one graph attribute the decoder cannot learn from the words, which is where the reviewer's reading
(stated or implied, how deniable) is not in the text's surface.

## 9. The graph as the output (2027-01-01)

The aim going forward is a new kind of output more than a readable weight: a model trained to predict the graph,
with an embedding graph in the middle (one embedding per entity span, one per relation between words) that the
raters' model reads and that other tasks can reuse, possibly carrying more than the discrete labels name. The
trade between a readable weight and a better fit (section 7) belongs to the joint model over Opus's graph, not to
this line.

| Piece | Decoder today (section 8) | Needed |
|---|---|---|
| entity embedding | per-token state; node link to a static table initialized from the backbone's input embeddings of the node name | a span embedding = static node + contextual offset |
| relation embedding | a vector on the predicate word only (top-10 retrieval 0.10) | a pair embedding r_ij from both ends (biaffine or MLP), anchored to a static relation table (the 439 canonical relations, 56 families) |
| edge attributes | valence, type, carriage per predicate token | on r_ij, plus per-edge harm, mobilization and violence (section 7's labels) and the serves link as a score between two edges |
| reader | stage B: an MLP over soft graph features, every word an edge, summed | the rater embedding as the query of attention over the r_ij (the traversal); embeddings only, never the discrete labels |
| order | A graph, B reader, C/D fine-tune | the same |

Tests of whether the middle holds more than the labels: (1) a held-out field, training one variant without the
per-edge severity heads and probing r_ij linearly for severity against the same probe on the backbone's states;
(2) votes through the bottleneck, stage C passing the joint parsers (0.361) while the graph heads keep their stage-A
scores; (3) reuse, the MHS decoder frozen and read on Latent Hatred, D3CODE and Wikipedia Talk with a new reader
only; (4) disagreement, the raters' axes lining up with directions in the relation space on edges where raters split.

Proposed next build, stage A2: pair embeddings (d 128) and their heads (arc, valence, carriage, type, harm,
mobilization, violence, relation family, serves) added to the decoder, graph loss only on frozen states, five seeds
at about 20 to 30 minutes each, plus one variant without the severity heads for test (1). B and C then run on A2
rather than on today's decoder.

Built and run (2027-01-01; report/graph-decoder.md, sections A2, B2, C2), five seeds each. What differs from the
table above: the relation tables are the values that occur on MHS own edges in outputs/graphs/edges_relations.parquet,
422 canonical relations and 58 family labels (the inventory counts 439 relations in 56 families; the parquet's
family column has 59 values across corpora, more than the inventory's 56, not traced); the serves link was not built. Against the four tests:

- (1) held-out field: passed for harm and violence, not mobilization. A linear probe on the pair embeddings of a
  variant trained without the severity heads reads per-edge harm at macro F1 0.488 and violence at 0.384, against
  0.429 and 0.341 on the backbone's states for the same two spans (each at its best C on seed 0; 128 dimensions
  against 2,048), and about 60% of the way to the severity-trained pair embedding (0.527, 0.420). Mobilization
  0.492 against the backbone's 0.515.
- (2) votes through the bottleneck: half. C2 (0.3662) beats the frozen B2 (0.3690) by 0.0028 [0.0011, 0.0048] and
  keeps or raises every graph head, but stays 0.005 behind the joint parsers (wg_l01 0.3611, words_l01 0.3609).
- (3) reuse on Latent Hatred, D3CODE and Wikipedia Talk, and (4) the raters' axes against directions in the
  relation space: not run.

Open: stage D (the backbone's top layers unfrozen under C2) is the direct test of whether the gap to the joint
parsers is the frozen backbone; a word-level channel beside the pairs in the reader is the cheaper test of whether
it is the span bottleneck. Both to be asked before launching.
