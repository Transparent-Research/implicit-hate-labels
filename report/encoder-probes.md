# Frozen probes of the encoder against the network labels, and the routing ceiling

Status: in progress, started 2026-12-28 on the plan in NEXT.md ("Graph heads inside the encoder"). Done: the three
probes at every layer of ModernBERT-large on MHS (seed 0). Running: the panel B ceiling (control, gold, uniform arms).

## The question

The network labels give every topic, predicate and modifier of an MHS comment the words that carry it, so the graph
can be supervised per token and per token pair inside the encoder rather than aligned per post (word-graph.md). Before
training anything into the backbone, two questions decide the design. Where in the frozen encoder are the tags, the
arcs and the nodes already recoverable, and does the attention carry the arcs or only the states? And does routing
along the labeled arcs change the vote prediction at all: if a head's attention is replaced by the gold arcs, for
free, in training and at test, does the vote NLL move? If it does not, the arc matrix is a probe target and not a
mechanism, and the arc head of the design is the biaffine one.

## What the labels supply (experiments/encoder_probes.py targets)

Every word string in a label is found in its comment (99.99% verbatim) and mapped to the ModernBERT tokens it covers;
a token can be in a topic's words and a predicate's words at once.

| Target | Count on MHS (39,565 comments) | Definition |
|---|---|---|
| tags | 104,368 topics, 127,922 predicates, 46,644 modifier strings | per token, three bits: in a topic's words, a predicate's words, a modifier's words |
| arc rows, arg | 117,398 | the first token of a predicate's words -> the tokens of its argument topics' words (every mention) |
| arc rows, mod | 46,320 | the first token of a modifier string -> the tokens of its predicate's words |
| topic spans | 95,237 | a topic's tokens -> its node (the label's node string, normalized; the inventory's name where it matches, 52% of spans) |

Predicates with no words of their own (implied, 4.5%) have no row; of the rest, those whose arguments are all implied or
whose words fall beyond the 192-token truncation have none either (3.9%). The 2,000 blind labelings (the same comments labeled without the earlier edges) give the same
tables for a second test on the test comments among them.

## The probes (experiments/encoder_probes.py fit)

The backbone runs frozen with eager attention, once per epoch over the training comments, and every layer's probes
train on the same pass (three epochs, Adam 1e-3, batches of 48 comments). The states are layer-normalized without
parameters before the probes, so a layer's scale does not set its probe's pace. Layer 0 is the embedding output,
layers 1 to 28 the encoder layers' outputs, "29n" the final norm's output (what the text residual reads).

- tags: a linear probe per token, three sigmoids; token F1 per tag.
- nodes: a linear probe on the mean of the span's states over the 242 node strings with 20 or more training spans
  (51% of training spans; the rest are strings the labeler used fewer than 20 times); top-1 and top-5 accuracy on test spans of those classes.
- arcs A (the biaffine head of the design, Dozat and Manning): q = W_q h_i, k = W_k h_j, s_ij = q U k + b k, one
  (U, b) per arc type; the row's softmax over the comment's word tokens; loss -log of the gold mass; "hit" is the argmax
  falling in the gold set. Chance (the gold share of a row's tokens) is 0.188.
- arcs C (the MLP over the heads' logits, Clark et al. 2019): the same rows and loss, the score of a pair an MLP over
  the layer's 16 pre-softmax attention logits at (i, j) and (j, i); the layer's attention is the only input.
- heads: no parameters; each head's attention row at the row token, its argmax over the comment's word tokens (the row
  token itself excluded), scored against the gold set; the best head per layer.

Protocol: MHS 70/10/20 by comment (ihl.mhs.split, the joint model's split), seed 0; 27,695 training comments, the
test comments' given-edges labels (7,914 comments) the test, their blind labels (421 comments) a second test.

## Results: where the graph already is

Test comments' given-edges labels, seed 0, after three epochs (results/exp6/encoder_probes.json; the full 30-layer
table from `encoder_probes.py report`). Arc "hit": the row's argmax falls in the gold set; chance 0.188.

| Layer | Tag F1 topic / predicate / modifier | Node top-1 / top-5 | Arc A (states) arg / mod | Arc C (attention) arg / mod | Best head arg / mod |
|---|---|---|---|---|---|
| 0 (embeddings) | 0.648 / 0.658 / 0.427 | 0.736 / 0.915 | 0.570 / 0.351 | - | - |
| 4 | 0.718 / 0.709 / 0.468 | 0.745 / 0.923 | 0.694 / 0.546 | 0.592 / 0.548 | 0.332 / 0.383 |
| 8 | 0.735 / 0.716 / 0.454 | 0.746 / 0.925 | 0.710 / 0.556 | 0.607 / 0.641 | 0.198 / 0.272 |
| 12 | 0.755 / 0.727 / 0.488 | 0.745 / 0.927 | 0.733 / 0.615 | 0.667 / 0.634 | 0.212 / 0.288 |
| 15 | 0.763 / 0.733 / 0.498 | 0.747 / 0.931 | **0.769** / 0.644 | 0.694 / 0.657 | 0.237 / 0.444 |
| 17 | 0.767 / 0.733 / **0.518** | 0.747 / 0.931 | 0.766 / 0.648 | **0.721** / **0.669** | **0.475** / 0.354 |
| 18 | **0.768** / **0.735** / 0.515 | 0.746 / 0.932 | 0.762 / 0.635 | 0.712 / 0.635 | 0.441 / 0.379 |
| 19 | 0.766 / 0.732 / 0.511 | 0.747 / 0.930 | 0.762 / **0.650** | 0.705 / 0.662 | 0.329 / 0.431 |
| 21 | 0.766 / 0.728 / 0.513 | 0.747 / 0.934 | 0.751 / 0.635 | 0.703 / 0.675 | 0.137 / 0.227 |
| 24 | 0.762 / 0.719 / 0.504 | 0.752 / 0.937 | 0.751 / 0.598 | 0.600 / 0.571 | 0.150 / 0.172 |
| 28 | 0.749 / 0.715 / 0.480 | 0.752 / 0.938 | 0.726 / 0.580 | 0.602 / 0.621 | 0.231 / 0.257 |
| 29n (final norm) | 0.749 / 0.716 / 0.484 | 0.749 / 0.938 | 0.719 / 0.584 | - | - |

Arc NLL (-log gold mass per row) follows the hits: A reaches 0.742 nats on arguments at layer 15 (1.164 at the
embeddings, 0.909 at the final norm), C 0.834 at layer 17. On the 421 test comments with blind labels every probe
scores higher (layer 17: tags 0.792 / 0.747 / 0.492, arc A 0.806 / 0.681, arc C 0.755 / 0.708, nodes 0.757), the
rows the blind labeler draws being closer to the text; the layer curve is the same.

- The graph lives in the middle. Tags peak at layers 17 to 18, the biaffine arcs at 15 to 17, the attention probe at
  17, and all fall by two to five points through the top layers to the final norm, which is what the text residual
  and the word-graph parser have read so far. The deep-supervision layers of the design should sit at 15 to 19, not
  only at 28.
- The states carry more of the arcs than the attention does, and most of what the attention carries is in a few
  heads. The biaffine probe beats the MLP over all 16 heads' logits at every layer (0.769 against 0.721 on arguments
  at their peaks; on modifiers the two are close, 0.650 against 0.675). One head at layer 17 (head 7) puts its own
  argmax on the argument 0.475 of the time with no training at all, against a mean head of 0.20 and chance 0.19; the
  best modifier head (layer 7, head 11) 0.447. So the arcs are partly a routing the pretrained encoder already does,
  but a readout of the states recovers them better than any reading of the attention.
- Node identity is lexical. The node probe is flat across layers (0.736 at the embeddings, 0.754 at the top; top-5
  0.92 to 0.94): which of the 242 frequent nodes a topic span names is settled by its words, not by context, so the
  link head of the design needs no depth and the question for the nodes is coverage of the long tail (half the
  training spans name a string used fewer than 20 times), not the layer.
- Modifier words are the weak target: F1 0.52 at best, recall 0.42 at precision 0.68. Hedges and intensifiers are
  sparse (one to two tokens, in a third of predicates), and which words count as hedging a predicate is a judgment
  the labels do not repeat exactly (the pilot measured the predicate words' Jaccard at 0.70 on a repeat; modifiers
  were not measured separately).
- The probes are close to converged: layer 17's arc A went 0.739 / 0.771 / 0.766 over the three epochs, arc C 0.702
  / 0.715 / 0.721, tags within 0.005.

## The routing ceiling (experiments/encoder_ceiling.py)

(filled in when the arms complete)
