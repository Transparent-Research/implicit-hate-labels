# The graph decoder, staged

The question (2026-12-31): can a small Transformer placed after the encoder's final token states output the
entity-relation graph, trained on the graph first with the encoder frozen, then read by the raters, then fine-tuned?
The earlier encoder-side lines trained the graph as an auxiliary beside the votes from the first step (the word-to-
graph parser at lambda 0.1, the graph heads); the staged order had not been run. This report covers stage A (graph
only, frozen) and stage B (the frozen decoder read by the joint model), five seeds each, then the ER decoder of
architecture-review.md section 9 (2027-01-01): stage A2 (an embedding per entity span and per relation between a
predicate span and an entity span, graph loss only), B2 (a rater-query attention reader over the pair embeddings,
decoder frozen) and C2 (the decoder unfrozen toward the votes with the A2 loss kept), five seeds each.

Code: src/ihl/graphdecoder.py (the module), experiments/graph_decoder.py (targets, fit, read; targets2, fit2,
probe, read2, compare2 for the ER decoder; report), logs/graph_decoder.sh, logs/graph_decoder_A2.sh,
logs/graph_decoder_probe.sh, logs/graph_decoder_read2.sh. Results: results/exp6/graph_decoder.json,
outputs/graph_decoder/.

## The decoder

```
frozen ModernBERT-large final-norm token states (1024; outputs/word_graph/mhs_wordgraph.pt)
  -> LayerNorm + Linear 384 -> 2-layer Transformer (6 heads, pre-norm, dropout 0.1) -> LayerNorm      5.0M parameters
  per token:
    tags        topic / predicate / modifier word                       <- network labels' words
    node        link into the 610-node inventory (+ other:<type>);      <- the topic's node, mapped as the joint model
                memory = Linear(backbone input embeddings of the node      maps it (80,374 of 95,237 found topics)
                name, mean over its tokens) + a free offset
    arcs        biaffine, predicate -> argument words, modifier -> predicate words (-log gold mass)
    relation    unit vector, InfoNCE (tau 0.05) against the joint         <- the v8 edge the predicate accounts for,
                model's phrase space (ModernBERT-large, PCA 128)            through the network labels' stance links
    attributes  valence (3), target type (7), carriage (4) of that edge; the predicate's device (7)
```

Every head is trained and applied per token (each token of a topic or predicate span is a training position), which
removes the span-mean-trained, token-applied mismatch the graph heads had (architecture-review.md section 3.1).
The stance links from the network labels to the v8 edges are trustworthy: of 80,689 linked edges the stance's
valence agrees with the v8 edge's on 99.6% and the topic's type with the edge's target type on 99.2%.

Why the final norm and not layer 17 (where the frozen probes peak): stage D unfreezes the backbone's top layers, and
the decoder has to sit on the output those layers change; the trainable Transformer is there to recover what the
last layers lose. It does, for topics and arguments (below).

## Stage A: the graph alone, frozen backbone

Adam-W 5e-4 one-cycle, batch 64 comments, 12 epochs, best validation epoch kept (epoch 4 or 5 on every seed; the
validation loss rises after, so the decoder overfits early). MHS 70/10/20 by comment; test = the test comments with
network labels (7,914 on seed 0, the probes' set). Five seeds, 4 to 16 minutes a seed on the shared GPU.

| Target | Decoder, 5 seeds (sd) | Frozen probe, final norm | Frozen probe, layer 17 (best layer) | Majority |
|---|---|---|---|---|
| topic tag F1 | 0.775 (0.005) | 0.749 | 0.767 | |
| predicate tag F1 | 0.736 (0.005) | 0.716 | 0.733 | |
| modifier tag F1 | 0.509 (0.020) | 0.487 | 0.512 | |
| predicate -> argument arc, hit at the first token | 0.767 (0.006) | 0.717 | 0.760 | chance 0.19 |
| modifier -> predicate arc, hit at the first token | 0.619 (0.006) | 0.576 | 0.633 | |
| node of a topic span, top-1 / top-5 (610 nodes) | 0.535 / 0.840 | 0.750 (a different task: 34k label strings, classes with 20+ spans) | 0.747 | 0.170 |
| edge valence | 0.787 (0.004) | | | 0.697 |
| edge target type | 0.587 (0.002) | | | 0.325 |
| edge carriage | 0.829 (0.003) | | | 0.827 |
| predicate device | 0.741 (0.005); irony recall 0.27 | | | 0.702 |
| edge relation, top-1 / top-10 among 12,259 test phrases | 0.020 / 0.099 (median rank 321) | | | |

Reading. Over the frozen final states the decoder gains 2 to 5 points on every word-level target and matches or
beats the best single layer's probe on topics, predicates and arguments; it is level on modifiers. The edge
attributes are learned where they vary with the words (valence +9 points over the majority, target type +26) and
not at all for carriage (at the majority): whether an edge is stated or implied, and how deniable, is not read off
the predicate's words. Relations in the joint model's phrase space are retrieved poorly (top-10 0.10 among 12k
phrases), which is the same weakness section 7 of the architecture review finds in the joint model's weights: that
space does not separate a call for killing from other hostile phrases. Node top-1 over the 610-node inventory is
0.535, top-5 0.84; the inventory's seven other:<type> buckets and near-synonym nodes make top-1 hard, and it is not
comparable to the probe's node number, which scores label strings with twenty or more training spans.

## Stage B: the frozen decoder read by the raters

The joint model of word_graph.py (rater_scalar+comment reader, a global comment draw, no Opus feature at test time)
reads the decoder's soft graph: every word a candidate edge gated by its predicate tag, its features its state, the
arc-weighted state of its arguments and their expected node embedding, the relation vector and the attribute
distributions, through an MLP to d_h 32. The decoder's body is frozen; the MLP and the joint model train on the
votes.

| Arm, seed 0 | Test vote NLL | Reads at test time |
|---|---|---|
| opus_text (Opus's graph + frozen text) | 0.3534 | Opus graph |
| words_l01 (parser over words, lambda 0.1) | 0.3540 | words |
| wg_l01 (the v1 parser, lambda 0.1) | 0.3561 | words |
| wg_l0 (the same parser, votes only) | 0.3588 | words |
| **stage B (graph-first decoder, frozen)** | **0.3678** (best epoch 34 of 40, 40 min) | words |
| text (frozen mean-pooled residual) | 0.3688 | words |

On seed 0 the frozen graph-first decoder is level with the frozen text residual (-0.001) and 0.009 behind the
same kind of parser trained on the votes alone (wg_l0). One seed does not settle the second comparison: wg_l0's
paired gap to text runs from -0.013 to +0.019 across the five seeds (-0.010 on seed 0), so seeds 1 to 4 of stage B
(about 40 minutes each) are needed before saying the frozen graph features are worse for the votes than vote-
trained ones. The reading if they hold: frozen at the graph's optimum, the decoder keeps what the labels name and
loses what the ratings would have taught it. The best epoch at 34 of 40 says the edge MLP was still improving.

Five seeds (2026-12-31; seeds 1-4 in logs/graph_decoder_B_seed*.log): 0.3678, 0.3689, 0.3775, 0.3655, 0.3710, mean
0.3701 (sd 0.0046). Against the five-seed means of report/word-graph.md:

| Arm, five seeds | Test vote NLL |
|---|---|
| opus_text | 0.3582 |
| words_l01 | 0.3609 |
| wg_l01 | 0.3611 |
| **stage B (graph-first decoder, frozen)** | **0.3701** |
| wg_l0 (votes only) | 0.3708 |
| text | 0.3744 |

Over seeds the seed-0 gap to wg_l0 does not hold: the frozen graph-first decoder is level with the same kind of
parser trained on the votes alone (-0.0007), 0.004 better than the frozen text residual, and 0.009 behind the
parsers trained on votes and the graph together. Graph pretraining alone gives the reader as much as vote training
alone; the two together are better than either, which is the case for stage C (the decoder unfrozen toward the
votes with the graph loss kept). The stage-B fits save per-comment predictions in the format of word_graph.py
compare (outputs/graph_decoder/stageB_seed*.npz); the paired intervals against stage B are in the B2 and C2 tables
below.

## Stages C and D on the first decoder (configured; C superseded by C2 below)

STAGES in experiments/graph_decoder.py holds their configurations. Neither has the code path it needs yet:

- C: the decoder unfrozen at lr 1e-4 with the stage-A loss kept at lambda 0.1. Needs GraphDecoder.aux_loss (the
  stage-A loss on the batch's comments, the targets moved to the GPU) so J.fit's encoder_loss can call it. Cost:
  about the v1 parser's, 30 to 45 minutes a seed (12-20 GB), five seeds about 3 hours in sequence.
- D: as C with the backbone's layers from 20 up unfrozen (lr 1e-5, warm-up and linear decay as graph_heads.py),
  the token states recomputed in the fit instead of read from the frozen table. Needs the backbone inside the
  encoder path (graph_heads.py has the pieces). Cost: on the order of the graph-heads runs, 25 minutes a seed there
  for votes alone, so about 45 to 90 minutes a seed with the reader and the graph loss, five seeds 4 to 7 hours,
  25-35 GB of the shared memory. To be asked before launching.

If stage B's seed-0 gap to wg_l0 holds over seeds, it is the case for C: the decoder has to be allowed to move
toward the votes. If C only recovers
wg_l01, the staged order buys a readable graph (the word-level heads above) at no cost in NLL, which is what the
order was for; if it passes words_l01, the graph pretraining helps the votes.

## Stage A2: the ER decoder (2027-01-01)

The first decoder's relation is one vector on the predicate word, and it retrieves poorly (top-10 0.10 of 12k
phrases). A2 adds the middle the section-9 aim asks for: one embedding per entity span and one per relation between
a predicate span and an entity span, each anchored to a static table that starts from the backbone's own input
embeddings of its name.

```
the stage-A decoder (frozen final-norm states -> 2-layer Transformer), plus:
  entity    e_s  = attention pool over the span's decoder states (SpanPool: the swappable piece a learned
                   phrase compression would replace), read against the 610-node table (node link loss kept)
  relation  r_ps = LN(A p + B e + (C p) * (D e) + F x_p), d 128; p the predicate span's pooled state, e the entity
                   span's, x_p the predicate's pooled input token embeddings (the relation starts from its words)
  anchors   softmax of r_ps over a static table of the 422 canonical relations and one of the 58 family labels that
            occur on MHS own edges (outputs/graphs/edges_relations.parquet; the inventory has 439 and 56), each
            Linear(backbone input embeddings of the name) + a free offset
  heads on r_ps: exists (is the entity one of the predicate's arguments), valence, target type, carriage, harm (6),
            mobilization (3), violence (5) from data/exp2/edge_severity, joined through the network labels'
            stance links as the stage-A attribute targets are
  5.75M parameters; spans at most 12 topic and 16 predicate per comment (none capped)
```

Targets (outputs/graph_decoder/mhs_targets_er.pt): 39,565 comments, 95,237 topic spans, 122,131 predicate spans,
353,422 candidate pairs of which 152,707 are arguments and 131,387 link to a v8 own edge with its severity. Training
uses gold spans; at read time (B2, C2) the spans are the runs of the predicted tags.

Five seeds, test comments (mean +- sd over seeds; macro F1 beside accuracy where the majority class dominates):

| Head on r_ps | A2 | A2 without severity heads | Majority |
|---|---|---|---|
| exists (AUC / F1) | 0.838 / 0.721 | 0.843 / 0.724 | 0.432 positive |
| entity node, top-1 / top-5 | 0.598 / 0.876 | 0.601 / 0.876 | 0.170 |
| valence, acc / macro F1 | 0.867 / 0.698 | 0.868 / 0.698 | 0.752 |
| target type, acc / macro F1 | 0.792 / 0.692 | 0.792 / 0.692 | 0.384 |
| carriage, acc / macro F1 | 0.905 / 0.316 | 0.904 / 0.320 | 0.901 |
| canonical relation (422), top-1 / top-5 | 0.203 / 0.462 | 0.205 / 0.466 | 0.029 |
| relation family (58), top-1 / top-5 | 0.380 / 0.769 | 0.378 / 0.771 | 0.097 |
| harm (6), acc / macro F1 | 0.729 / 0.515 (+- 0.014) | (not trained) | 0.505 |
| mobilization (3), acc / macro F1 | 0.917 / 0.543 (+- 0.028) | (not trained) | 0.910 |
| violence (5), acc / macro F1 | 0.931 / 0.424 (+- 0.017) | (not trained) | 0.932 |

Seed sds are 0.001 to 0.014 except where marked. The pair embedding carries what the per-token heads of stage A
carried (valence and target type well above the majority, carriage still at it) and names the relation from a
closed table where the per-word vector could not retrieve it from the open phrase set: 20% top-1 and 46% top-5 of
422 canonical relations, 38% and 77% of 58 families. The stage-A heads on the same decoder are unchanged (topic tags
0.770, node top-1 0.584, relation top-10 0.099, edge valence 0.787). Dropping the severity heads costs the other
heads nothing. Harm is learned (macro F1 0.52 against a majority 0.505 in accuracy); violence and mobilization sit
at the majority in accuracy, their macro F1 carried by the rare classes. Each seed took 6 to 26 minutes on the
shared GPU (about 3.1 GPU-hours for the ten fits).

**The held-out field.** The test of whether the middle holds more than the labels: a linear probe (logistic, 30,000
training pairs, standardized features) for per-edge harm, violence and mobilization on the frozen r_ps of the
variant trained without the severity heads, against the same probe on the backbone's final states for the same pair
(the mean over the predicate span and over the entity span, concatenated: 2,048 dimensions against 128). Gold spans,
26,236 test pairs per seed.

Five seeds at C 1 (macro F1, mean +- sd; accuracy in parentheses):

| Features | Dim | Harm (6) | Violence (5) | Mobilization (3) |
|---|---|---|---|---|
| backbone states, the pair's two spans | 2,048 | 0.392 +- 0.004 (0.641) | 0.312 +- 0.007 (0.883) | 0.496 +- 0.007 (0.881) |
| **r_ps of A2 without severity heads (held out)** | 128 | **0.481 +- 0.005 (0.720)** | **0.379 +- 0.011 (0.931)** | 0.485 +- 0.015 (0.913) |
| r_ps of A2 (severity trained), probe | 128 | 0.516 +- 0.006 (0.727) | 0.426 +- 0.018 (0.931) | 0.563 +- 0.024 (0.917) |
| A2's own severity heads | 128 | 0.515 +- 0.014 (0.729) | 0.424 +- 0.017 (0.931) | 0.543 +- 0.028 (0.917) |
| majority class (accuracy) | | (0.505) | (0.932) | (0.910) |

The backbone probe at C 1 falls below the majority in accuracy on violence and mobilization, the sign of an
under-regularized probe on 2,048 dimensions, so seed 0 was rerun over C (logs/graph_decoder_probe_C*_seed0.log;
C chosen on the test pairs, which flatters both sides alike):

| Seed 0, macro F1 | C 1 | C 0.1 | C 0.01 | C 0.001 |
|---|---|---|---|---|
| backbone: harm / violence / mobilization | 0.399 / 0.311 / 0.502 | 0.414 / 0.331 / 0.508 | **0.429 / 0.341 / 0.515** | 0.416 / 0.294 / 0.485 |
| held-out r_ps: harm / violence / mobilization | 0.485 / 0.384 / 0.492 | **0.488 / 0.384 / 0.492** | 0.488 / 0.374 / 0.478 | 0.451 / 0.318 / 0.439 |

Each side at its best C, the pair embedding trained without ever seeing a severity label carries per-edge harm
better than the backbone's states for the same two spans (macro F1 0.488 against 0.429) and violence better (0.384
against 0.341), in 128 dimensions against 2,048; mobilization it does not (0.492 against 0.515). It gets about
60% of the way from the backbone to a pair embedding trained on severity (harm 0.429, 0.488, 0.527). So the
middle holds severity it was not asked for: training the pair to name the relation, its target and its valence puts
harm and violence within a linear read. That is test (1) of section 9 passed for harm and violence, not for
mobilization, whose rare classes (calls to act) the relation and its valence apparently do not imply.

## Stage B2: the raters attend over the pair embeddings

The reader is the traversal of section 9: the rater's embedding (z_j, demographics plus a free offset, as the joint
model builds it) is the query of 4 attention heads (d_k 32) over the comment's pair embeddings, every predicted
predicate span paired with every predicted entity span, each pair gated in the softmax by the decoder's P(exists),
with a null slot so a head may attend to nothing. Per head the attended value plus the attended bilinear score
(q_j^h . W_h r_ps), the four features mapped linearly to the utility beside the rater's threshold, the comment draw
and the ordered probit over the ten items (JointModel rater_edges "attn"). Word-only (the 45 Opus features held
constant), decoder frozen, votes only, five seeds; per-comment predictions saved, so the intervals are paired
(experiments/graph_decoder.py compare2, outputs/graph_decoder/compare2.json).

| Arm, five seeds | Test vote NLL | Paired difference of B2 [95% interval] |
|---|---|---|
| opus_text (Opus graph + frozen text) | 0.3582 | +0.0108 [+0.0081, +0.0135] |
| words_l01 | 0.3609 | +0.0081 [+0.0056, +0.0104] |
| wg_l01 (the v1 parser, votes and graph together) | 0.3611 | +0.0079 [+0.0055, +0.0102] |
| **stage B2 (ER decoder frozen, attention reader)** | **0.3690** | |
| stage B (first decoder frozen, summed MLP reader) | 0.3701 | -0.0011 [-0.0035, +0.0012] |
| wg_l0 (votes only) | 0.3708 | -0.0018 [-0.0044, +0.0007] |
| text (frozen) | 0.3744 | -0.0054 [-0.0081, -0.0028] |

Seeds 0.3616, 0.3691, 0.3831, 0.3650, 0.3662; rating AUC 0.913. Frozen, the ER decoder with the attention reader
is level with stage B and with the votes-only parser, and 0.005 ahead of frozen text: pair embeddings trained on the
graph alone give the raters what vote training alone gives, no more. B2 against B changes two things at once (the
decoder and the reader), so the tie does not say which one carries what. 76 GPU-minutes for the five fits.

## Stage C2: the decoder unfrozen toward the votes

As B2, with every decoder parameter unfrozen (lr 1e-4) and the A2 graph loss kept at lambda 0.1 on each batch's
labeled comments (the backbone stays frozen; stage D is not run). Five seeds.

| Arm, five seeds | Test vote NLL | Paired difference of C2 [95% interval] |
|---|---|---|
| opus_text | 0.3582 | +0.0079 [+0.0052, +0.0106] |
| words_l01 | 0.3609 | +0.0053 [+0.0030, +0.0076] |
| wg_l01 | 0.3611 | +0.0051 [+0.0028, +0.0073] |
| **stage C2** | **0.3662** | |
| stage B2 | 0.3690 | -0.0028 [-0.0048, -0.0011] |
| stage B | 0.3701 | -0.0040 [-0.0063, -0.0017] |
| wg_l0 | 0.3708 | -0.0046 [-0.0073, -0.0020] |
| text | 0.3744 | -0.0082 [-0.0109, -0.0056] |

Seeds 0.3598, 0.3645, 0.3781, 0.3658, 0.3627; rating AUC 0.917; best epochs 3 to 7. Fine-tuning helps (-0.003 on
B2) but closes only a third of the gap to the parsers trained on votes and graph together from the first step, which
stay 0.005 ahead. The graph heads did not pay for it; on the test comments the fine-tuned decoders score at or above
A2 on every head:

| Head (five-seed mean) | A2 | after C2 |
|---|---|---|
| exists AUC | 0.838 | 0.842 |
| entity node top-1 | 0.598 | 0.607 |
| canonical relation top-1 / top-5 | 0.203 / 0.462 | 0.210 / 0.473 |
| family top-1 | 0.380 | 0.386 |
| harm macro F1 | 0.515 | 0.520 |
| violence macro F1 | 0.424 | 0.423 |
| stage-A relation top-10 (open phrase set) | 0.099 | 0.121 |
| topic tags F1 / node top-1 | 0.770 / 0.584 | 0.772 / 0.592 |

So the section-9 test (2), "stage C passing the joint parsers while the graph heads keep their stage-A scores",
half holds: the heads keep (and gain a little), the votes do not pass. The votes are not fighting the graph. One
reading, not tested here: with the backbone frozen, a reader limited to 128-dimensional pair embeddings of predicted
spans sees less than the v1 parser's per-word edges, which cover every token. Stage D (the backbone's top layers
unfrozen) or a word-level channel beside the pairs would test it. 98 GPU-minutes for the five fits.

GPU use for A2, B2, C2 and the probes: about 6.5 GPU-hours on the shared card, about 2 hours of wall clock.

## Known issues (code review, 2027-01-01; not rerun)

A review of the decoder code found no split leakage and no misalignment in the joins (joint-data slots,
edges.parquet, edges_relations.parquet and edge_severity agree on all 85,359 edges; the probe trains on train
comments and scores test comments; C2's graph loss is applied at weight 0.1 on training-batch comments only). Three
small issues would move the numbers above; none is expected to change a conclusion:

1. The frozen decoder runs with dropout on in B and B2 (`J.fit` calls `model.train()`), so training sees slightly
   different hard span tags and gates than evaluation. Expected effect under 0.002 vote NLL, direction unknown. Fix:
   keep the encoder in eval mode when `decoder_train` is "none" or "out"; rerun B2 (about 76 GPU-minutes).
2. The read-time span caps bind on predicted spans (gold spans never hit them): on 1,500 seed-0 test comments, 4.3%
   exceed 12 topic runs and 1.8% exceed 16 predicate runs, dropping about 3.3% of topic runs and 1.5% of predicate
   runs, all late spans in long comments. Expected effect under 0.001. Fix: raise S_TOPIC/S_PRED at read time;
   rerun B2 and C2.
3. `cmd_targets2` takes the canonical relation and family from the phrase, not the edge; 240 phrases carry more than
   one label, so 0.43% of pair targets have the wrong canonical relation and 0.82% the wrong family. The A2
   accuracies (0.203 / 0.380) move by at most about 0.5 points. Fix: key on (id, slot); rerun targets2, fit2 and
   downstream.
