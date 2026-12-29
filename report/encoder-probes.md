# Frozen probes of the encoder against the network labels, and the routing ceiling

Status: in progress, started 2026-12-28 on the plan in NEXT.md ("Graph heads inside the encoder"). Done: the three
probes at every layer of ModernBERT-large on MHS (seed 0); the panel B ceiling (control over five seeds, gold and uniform over three).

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
whose words fall beyond the 192-token truncation have none either (3.9%). A label gives word strings, not positions:
every occurrence of a string is tagged, and a row sits on the first token of the earliest occurrence, which for a
repeated common word can be a different mention than the labeler meant. The 2,000 blind labelings (the same comments labeled without the earlier edges) give the same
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
table from `encoder_probes.py report`). Arc "hit": the row's argmax falls in the gold set, the row token itself excluded; chance 0.190.

| Layer | Tag F1 topic / predicate / modifier | Node top-1 / top-5 | Arc A (states) arg / mod | Arc C (attention) arg / mod | Best head arg / mod |
|---|---|---|---|---|---|
| 0 (embeddings) | 0.648 / 0.658 / 0.427 | 0.735 / 0.914 | 0.559 / 0.358 | - | - |
| 4 | 0.718 / 0.709 / 0.460 | 0.743 / 0.922 | 0.679 / 0.560 | 0.590 / 0.548 | 0.336 / 0.383 |
| 8 | 0.735 / 0.716 / 0.456 | 0.746 / 0.926 | 0.696 / 0.559 | 0.598 / 0.638 | 0.200 / 0.272 |
| 12 | 0.756 / 0.727 / 0.494 | 0.744 / 0.927 | 0.732 / 0.612 | 0.674 / 0.638 | 0.214 / 0.288 |
| 15 | 0.763 / 0.733 / 0.500 | 0.748 / 0.932 | 0.739 / 0.643 | 0.694 / 0.658 | 0.240 / 0.444 |
| 17 | 0.767 / 0.733 / 0.512 | 0.747 / 0.931 | 0.760 / 0.633 | 0.719 / 0.666 | 0.481 / 0.354 |
| 18 | 0.768 / 0.735 / 0.515 | 0.746 / 0.931 | 0.751 / 0.647 | 0.712 / 0.633 | 0.447 / 0.379 |
| 19 | 0.766 / 0.732 / 0.513 | 0.747 / 0.930 | 0.757 / 0.636 | 0.696 / 0.667 | 0.333 / 0.431 |
| 21 | 0.766 / 0.727 / 0.519 | 0.747 / 0.932 | 0.747 / 0.649 | 0.702 / 0.678 | 0.139 / 0.227 |
| 24 | 0.762 / 0.719 / 0.501 | 0.753 / 0.939 | 0.734 / 0.618 | 0.593 / 0.571 | 0.152 / 0.172 |
| 28 | 0.749 / 0.715 / 0.480 | 0.749 / 0.938 | 0.720 / 0.562 | 0.594 / 0.616 | 0.234 / 0.257 |
| 29n (final norm) | 0.749 / 0.716 / 0.487 | 0.750 / 0.937 | 0.717 / 0.576 | - | - |

Arc NLL (-log gold mass per row) follows the hits: A reaches 0.776 nats on arguments at layer 17 (1.207 at the
embeddings, 0.939 at the final norm), C 0.850 at layer 17. On the 421 test comments with blind labels every probe
scores higher (layer 17: tags 0.791 / 0.747 / 0.486, arc A 0.801 / 0.645, arc C 0.749 / 0.712, nodes 0.762), the
rows the blind labeler draws being closer to the text; the layer curve is the same.

- The graph lives in the middle. Tags peak at layers 17 to 18, the biaffine arcs at 17 (arguments) and 18 to 21
  (modifiers), the attention probe at 17, and all fall by two to five points through the top layers to the final norm, which is what the text residual
  and the word-graph parser have read so far. The deep-supervision layers of the design should sit at 15 to 19, not
  only at 28.
- The states carry more of the arcs than the attention does, and most of what the attention carries is in a few
  heads. The biaffine probe beats the MLP over all 16 heads' logits on arguments at every layer (0.760 against 0.719
  at their peaks); on modifiers the two are close (0.649 against 0.678). One head at layer 17 (head 7) puts its own
  argmax on the argument 0.481 of the time with no training at all, against a mean head of 0.20 and chance 0.19; the
  best modifier head (layer 7, head 11) 0.447. So the arcs are partly a routing the pretrained encoder already does,
  but a readout of the states recovers them better than any reading of the attention.
- Node identity is lexical. The node probe is flat across layers (0.735 at the embeddings, 0.755 at the top; top-5
  0.92 to 0.94): which of the 242 frequent nodes a topic span names is settled by its words, not by context, so the
  link head of the design needs no depth and the question for the nodes is coverage of the long tail (half the
  training spans name a string used fewer than 20 times), not the layer.
- Modifier words are the weak target: F1 0.52 at best, recall 0.42 at precision 0.68. Hedges and intensifiers are
  sparse (one to two tokens, in a third of predicates), and which words count as hedging a predicate is a judgment
  the labels do not repeat exactly (the pilot measured the predicate words' Jaccard at 0.70 on a repeat; modifiers
  were not measured separately).
- The probes are close to converged: layer 17's arc A went 0.733 / 0.753 / 0.760 over the three epochs, arc C 0.700
  / 0.710 / 0.719, tags within 0.005.

## The routing ceiling (experiments/encoder_ceiling.py)

Panel B's question, asked before any head is trained to predict the arcs: if one head's attention were the gold arc
matrix, would the vote prediction change? ModernBERT-large is fine-tuned on the votes through the joint rater model
(ihl.joint: rater scalar, global comment effect, the mean-pooled text residual over the final norm's states; no Opus
feature at test time, the "text" arm of word-graph.md with the backbone trainable from layer 14 up, 172M encoder
parameters at 2e-5, the head at 3e-3, batches of 64 comments with all their training ratings, early stopping on the
validation vote NLL). At attention layer 16, head 7 (state layer 17, the attention probe's peak and the best
untrained head), the attention rows of the tokens that have an arc in the labels (a predicate's first token, a
modifier's first token; about four rows per comment) are replaced by the gold distribution over the arc's targets,
uniform over the target tokens; a token that heads a predicate and a modifier at once (5.6% of rows) takes the
predicate's row. Every other row and head keeps the model's own attention. Layer 16 is one of ModernBERT's
sliding-window layers (every third layer is global), so for the few comments longer than its 64-token half-window
the replaced rows also reach tokens the head could not see; 87% of test comments fit inside the window.

| Arm (training @ test) | Seeds | Vote NLL | Each vote alone | Rating AUC |
|---|---|---|---|---|
| control @ none: no replacement | 5 | 0.3640 | 0.3708 | 0.908 |
| control @ gold: fine-tuned on votes only, gold rows at test (the plan's literal reading) | 5 | 0.3640 | 0.3708 | 0.908 |
| control @ uniform | 5 | 0.3640 | 0.3708 | 0.908 |
| gold @ gold: the arcs for free in training and at test (the ceiling) | 3 | 0.3663 | 0.3732 | 0.901 |
| gold @ none: trained with the gold rows, tested without them | 3 | 0.3665 | 0.3735 | 0.901 |
| uniform @ uniform: the same rows made uniform, both times | 3 | 0.3667 | 0.3735 | 0.902 |

Paired over test comments within each seed, votes together (the pairs use the seeds the two arms share):

| Paired | Difference | 95% interval | Per seed |
|---|---|---|---|
| gold @ gold - control @ none | +0.0023 | [+0.0008, +0.0037] | +0.004 +0.004 -0.001 |
| uniform @ uniform - control @ none | +0.0027 | [+0.0012, +0.0042] | +0.002 +0.004 +0.001 |
| gold @ gold - uniform @ uniform | -0.0004 | [-0.0020, +0.0012] | +0.002 -0.000 -0.003 |
| gold @ none - gold @ gold | +0.0002 | [+0.0001, +0.0002] | three seeds at 0.000 |
| control @ gold - control @ none | +0.0000 | [-0.0000, +0.0001] | five seeds at 0.000 |

The ceiling is flat, and slightly below the floor. Given the arcs for free in training and at test, the model is a
little worse than without them (+0.0023 [+0.0008, +0.0037] over three seeds), by the same amount as with the rows made
uniform (+0.0027), and the two replacements are level with each other (-0.0004 [-0.0020, +0.0012]): what the replaced
rows cost is the head's pretrained use of them, and the gold routing buys nothing back. A model trained with the gold
rows in place predicts the same votes when they are taken away (+0.0002, consistent across seeds and negligible), so
nothing it learned runs through them. Replacing a head's rows at test time in a model never trained with them changes
nothing either (+0.0000 on five seeds): four rows of one head out of 16 at one layer are too small a perturbation to
register. By the plan's reading, the arc matrix is a probe target and not a mechanism; the biaffine head of panel A
is the arc head for the reviewer read, and the deep-supervision question moves to the token heads (tags, nodes,
attributes) at layers 15 to 19.

What this does and does not test. LISA's gold-parse gains came from a head whose every row was the parse and whose
values flowed through it at every token; here the gold covers only the rows with arcs (predicates and modifiers)
and one head, so the routed signal is a few vectors per comment added to a 1024-wide residual, and the ceiling as
designed says that this routing is not where the labels' value lies, not that no attention-shaped use of the arcs
could matter. A wider test (several heads, or the argument tokens' rows pointed back at their predicates) is open.

The fine-tuned encoder alone. The control arm is the first model here that trains the backbone. Over the five seeds of
the word-graph protocol it reaches 0.3640 nats per vote (sd 0.0067 across seeds; 0.3708 with each vote alone, AUC
0.908), paired over the same test comments against the word-graph arms:

| Paired, five seeds | Difference | 95% interval | Per seed |
|---|---|---|---|
| control - frozen text residual (0.3744) | -0.0104 | [-0.0125, -0.0085] | -0.013 -0.011 -0.012 -0.007 -0.008 |
| control - word-graph parser, lambda 0.1 (0.3611) | +0.0029 | [+0.0009, +0.0048] | -0.001 -0.001 +0.002 +0.007 +0.007 |
| control - dependency tree, lambda 0.1 (0.3587) | +0.0053 | [+0.0033, +0.0073] | +0.003 +0.004 +0.003 +0.009 +0.007 |
| control - Opus's graph at test time + text (0.3582) | +0.0057 | [+0.0033, +0.0082] | +0.002 +0.004 +0.005 +0.010 +0.008 |

Fine-tuning the top half of the encoder on the votes takes back two thirds of what Opus's graph adds over the frozen
text residual, and the parser trained against the graph (frozen states, two adapter layers) keeps 0.003 on it, the
graph itself 0.006. So word-level structure still has something to add over fine-tuning alone, and the fine-tuned
backbone, not the frozen text residual, is the control the graph heads must beat. Two caveats. The fine-tune's recipe
was not tuned (2e-5 on layers 14 to 27, early stopping on the validation vote NLL with a floor of four epochs; the
best epoch fell between 1 and 4 and the validation curve is not smooth), and its seed-to-seed spread (0.3555 to
0.3741) is wider than the frozen arms'; seeds 3 and 4, where it trails the parser by 0.007, stopped at epochs 2 and 4.
A longer or gentler schedule may close part of the gap before any head is added.

## Reproduce

    uv run python experiments/encoder_probes.py targets                 # the labels as token tags, arc rows, topic spans
    uv run python experiments/encoder_probes.py fit --seed 0 --epochs 3   # every layer's probes, one frozen pass per epoch (~30 min)
    uv run python experiments/encoder_probes.py report
    HF_HUB_OFFLINE=1 uv run python experiments/encoder_ceiling.py fit --arms control --seeds 5 --save       # 10 to 45 min a seed, GPU sharing
    HF_HUB_OFFLINE=1 uv run python experiments/encoder_ceiling.py fit --arms gold,uniform --seeds 3 --save
    uv run python experiments/encoder_ceiling.py eval --arm control --layer L --head H   # a saved arm re-scored at another layer and head
    uv run python experiments/encoder_ceiling.py compare

The layer and head default to the probes' peak (results/exp6/encoder_probes.json). Both scripts set
TORCH_DISABLE_NATIVE_JIT=1 (torch 2.14's Triton kernel for the biaffine's rank-one backward needs Python headers this
machine lacks); HF_HUB_OFFLINE keeps a multi-seed run from hanging on a hub check between seeds once the weights are
cached. Results: results/exp6/encoder_probes.json, results/exp6/encoder_ceiling.json; per-comment scores and saved arms
under outputs/encoder_ceiling/.
