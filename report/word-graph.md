# The word-to-graph parser with a reviewer query

Status: in progress, started 2026-12-27 on the plan in NEXT.md ("Word-to-graph parser with a reviewer query"). Done:
v1 on MHS (five seeds, four graph weights); the grammar arms (a dependency tree, a CYK chart; five seeds); the
network-labels pilot and the labels on all of MHS; the target map pass. Next: the grammar arms supervised by the
network labels' words, then a lexicon induced from them as a teacher.

## The question

Every model so far reads Opus's graph as finished features and meets the text only in a late sum. The relation
embeddings of relation-embeddings.md ended within 0.005 nats of the joint model as reported, while the frozen text
residual is worth 0.03. Can a model build the graph from the words itself (some words are topics, some are
relations), with each rater reading that graph through a query, and does training it against Opus's graph help a
model that sees only the words at test time?

## v1

ihl.wordgraph.WordGraphParser reads the frozen ModernBERT-large token states (the backbone of the text residual)
through two trainable layers. Every position (the tokens, plus one implied-topic slot per target type for a topic no
word names) has a topic gate and a link into the node memory, a relation gate, a relation embedding in the e5 phrase
space (open-ended), a valence, a carriage, and an arc to the position of the topic it is said of. The relation
positions, each with its topic, are ihl.joint's edges: u_ij = sum_i gate_i * w(h_i) * exp(z_j . M h_i) + ..., so a
rater's embedding is a query over the soft graph. Ten survey items share the utility, one rater dimension, a global
comment effect.

The graph loss aligns the parser to Opus's graph without word-level labels: each of the comment's Opus target nodes
must be referred to by some position (noisy-OR), and each Opus edge is scored over whichever position carries it (its
phrase against the batch's phrases, valence, carriage, an arc to a position linked to its node), with words that
share a word with the edge as a prior. Lambda weighs it against the ratings. Word-only: the 45 graph features zeroed
at test time; Opus's graph is used only in training.

Vote NLL per rating averaged per test comment, MHS 70/10/20 by comment, five seeds, paired over test comments
(experiments/word_graph.py, results/exp6/word_graph.json):

| Arm | Votes together | Each vote alone | Rating AUC |
|---|---|---|---|
| text: rater scalar + the mean-pooled text residual | 0.3744 | 0.3822 | 0.899 |
| parser, lambda 0 (the architecture without the graph) | 0.3708 | 0.3770 | 0.905 |
| parser, lambda 0.1 | **0.3611** | **0.3661** | 0.916 |
| parser, lambda 0.3 | 0.3643 | 0.3696 | 0.910 |
| parser, lambda 1 | 0.3693 | 0.3751 | 0.909 |
| reference: Opus's graph at test time + the text residual | 0.3582 | 0.3628 | 0.919 |

| Paired | Together | Per seed |
|---|---|---|
| lambda 0.1 - text | -0.0133 [-0.0153, -0.0114] | -0.013 -0.011 -0.014 -0.013 -0.015 |
| lambda 0.1 - lambda 0 | -0.0097 [-0.0115, -0.0079] | -0.003 -0.029 -0.001 -0.009 -0.005 |
| lambda 0.3 - lambda 0.1 | +0.0032 [+0.0020, +0.0045] | +0.002 +0.002 +0.001 +0.002 +0.009 |
| lambda 1 - lambda 0 | -0.0015 [-0.0036, +0.0007] | +0.002 -0.023 +0.006 -0.001 +0.008 |
| lambda 0 - text | -0.0036 [-0.0058, -0.0015] | -0.010 +0.019 -0.013 -0.004 -0.010 |
| lambda 0.1 - Opus's graph | +0.0029 [+0.0004, +0.0054] | +0.003 +0.005 +0.002 +0.003 +0.001 |
| text - Opus's graph | +0.0162 [+0.0139, +0.0184] | +0.015 +0.016 +0.017 +0.017 +0.016 |

What the parser finds of Opus's graph on seed 0's 3,471 test comments (experiments/word_graph.py parse): with the
graph weighted 0.1, 0.3 and 1, topic nodes at precision 0.66 / 0.67 / 0.61 and recall 0.37 / 0.37 / 0.40 (0.54 /
0.55 / 0.53 of the Opus nodes among the parser's top k, k the number of Opus nodes); 10 to 12% of the edge alignment
on implied slots, 67 to 68% on words sharing a word with the relation phrase where any does. The relation gates are
soft: 0.16 positions per comment above 0.5 at lambda 0.1, 1.1 at lambda 1, against 2.3 Opus edges, so the family
recall of gated positions (0.04 / 0.08 / 0.18) understates what the joint model reads through gate x weight.

1. **Graph supervision helps a model that reads only the words.** Weighted 0.1, it lowers vote NLL by 0.013 against
   the text residual (every seed) and by 0.010 against the same parser trained without the graph (four seeds of five
   by 0.001 to 0.009, one by 0.029 where the unsupervised parser trained badly).
2. **Word-only comes within 0.003 nats of reading Opus's graph.** The text residual alone is 0.016 behind the joint
   model with Opus's graph; the supervised parser closes 82% of that gap with no Opus call at test time.
3. **Too much graph costs.** Lambda 0.3 is 0.003 worse than 0.1, lambda 1 no better than none: at the start the
   graph loss is about 50 nats per comment against 2 per rating, and a heavy weight trades the ratings for the
   alignment.
4. **The architecture without the graph gains a little** (0.004 against the text residual), from reading the tokens
   through trained layers and a rater query instead of one mean.

## The grammar arms

ihl.wordstruct, at lambda 0.1, over words (the frozen token states mean-pooled per word, punctuation its own word),
against v1 over words (words_l01) and v1 over tokens (wg_l01):

- tree_l01: a labeled non-projective dependency tree over the words, multi-root, its marginals in closed form from
  the matrix-tree theorem. A relation word's topic is a word attached to it, either direction, under the "of" label;
  one structured-attention step reads each word's expected parent and children.
- chart_l01: a weighted context-free grammar over labeled spans, parsed by CYK (inside algorithm, marginals by
  autograd): T topic, R relation, P predication (P -> R T | T R | P T | T P | R O | ...), C compound (C -> P P |
  ...), S stance, O other. A word's topic and relation gates are its preterminal marginals; a relation word's topic
  is a topic word in a predication with it; one structured-attention step reads the words that share a predication.

Both are checked against brute-force enumeration (tests/test_wordstruct.py). `word_graph.py show` prints each arm's
best tree or chart on eight test comments beside Opus's edges. The best tree takes each arc at its best label (an earlier decode
summed an arc's labels, which could prefer an arc with several middling labels; one arc in the forty example trees
changed).

Five seeds, 2026-12-28 (word_graph.py compare; parse on every test comment; show on eight):

| Arm | Votes together | Each vote alone | Rating AUC | Minutes per seed |
|---|---|---|---|---|
| v1 over tokens (wg_l01) | 0.3611 | 0.3661 | 0.916 | 28 |
| v1 over words (words_l01, the control) | 0.3609 | 0.3658 | 0.917 | 36 |
| dependency tree (tree_l01) | **0.3587** | **0.3636** | 0.918 | 58 |
| CYK chart (chart_l01) | 0.3597 | 0.3647 | 0.918 | 182 |
| reference: Opus's graph at test time + the text residual | 0.3582 | 0.3628 | 0.919 | 13 |

| Paired | Together | Per seed |
|---|---|---|
| tree - words | -0.0022 [-0.0036, -0.0006] | -0.001 -0.003 +0.001 -0.004 -0.004 |
| chart - words | -0.0012 [-0.0028, +0.0004] | +0.002 +0.002 -0.001 -0.001 -0.008 |
| chart - tree | +0.0010 [-0.0005, +0.0025] | +0.003 +0.005 -0.002 +0.003 -0.004 |
| words - tokens | -0.0002 [-0.0017, +0.0012] | -0.002 -0.003 -0.002 +0.002 +0.004 |
| tree - Opus's graph | +0.0005 [-0.0020, +0.0029] | -0.001 -0.000 +0.001 +0.001 +0.000 |
| chart - Opus's graph | +0.0014 [-0.0011, +0.0039] | +0.002 +0.005 -0.001 +0.005 -0.004 |

Where the graph loss lands, on all 3,471 test comments per seed (parse), and the best tree on the eight `show`
comments:

| | Alignment on implied slots, seeds 0-4 | On words sharing a word with the relation | Topic nodes: precision, recall at k |
|---|---|---|---|
| words | 0.12 0.73 0.11 0.15 0.27 | 0.67 0.10 0.69 0.68 0.66 | 0.67, 0.54 |
| tree | 0.65 0.19 0.24 0.25 0.24 | 0.20 0.63 0.62 0.64 0.63 | 0.69, 0.54 |
| chart | 1.00 0.74 0.97 1.00 0.98 | 0.00 0.09 0.01 0.00 0.01 | 0.67, 0.51 |

Words that are roots in the tree's best parse, seeds 0-4: 6% (a star around one word), 92%, 95%, 75%, 67%; the
supervised "of" label appears on 12 arcs on seed 1 and at most once on the others.

1. **Under a dependency tree, the word-only parser is level with reading Opus's graph.** 0.0022 below the
   word-level control (four seeds of five) and 0.0005 from the joint model with Opus's graph at test time, an
   interval that includes zero; v1 was 0.0029 from it, an interval that did not. The chart's 0.0012 is within noise
   and costs five times the time.
2. **Neither learns a grammar.** The tree's best parse is a star on seed 0 and nearly flat on the others; the
   arcs that carry relations to topics are soft marginals, not the best tree's arcs. The chart marks group words as
   T, leaves most other words S or O, and aligns 74 to 100% of the graph to the implied slots on every seed.
   Seed 0 misled about the tree: on seeds 1 to 4 it aligns 75 to 81% of the edges to words, as the word control
   does on four of its seeds.
3. **The tree's gain is likely its normalization, not a syntax.** Every word takes one parent or the root, and the
   parse is normalized over trees, so heads compete for each word; the arcs that carry relations to topics are
   constrained even when the best tree is flat. That reading fits the scores and the structures; an arm with the
   per-word competition but no tree constraint would test it.
4. **The chart's implied slots are its escape hatch.** They sit outside the grammar, so the cheapest way to fit
   the weak-alignment loss under a CFG is to leave the words unparsed. Next round, with the MHS network labels
   done: an edge whose words are in the comment aligns to those words (the slots take implied edges only), the
   preterminals and the tree's "of" arcs are supervised by the labels' topic, predicate and modifier words.

Seed 0's `show` (2026-12-27) is what first suggested the escape hatch: the tree a star around a function word with
34 of 40 relation rows from the slots, the chart all O with all 40.

## The network-labels pilot

*experiments/network_labels.py; results/exp6/network_labels_pilot.json. Run 2026-12-27 on the subscription lane
(Opus, 160 calls, $24 notional for the first pass, $17 per 1,000 posts).*

Each post labeled as a network: topics (with every word that refers to each, the author's in-group among them),
predicates of one topic or between two (with the words that express each and the words that hedge or ironize it,
carriage, deniability, device), the author's stance toward each topic derived from the predicates, and voice.
1,000 posts (500 Latent Hatred, 500 MHS) with their earlier edges given; the first 100 of each corpus again with
the edges (self-agreement) and again without them (what the edges steer).

| | Latent Hatred | MHS |
|---|---|---|
| Topics, predicates per post | 2.78, 2.83 | 2.66, 3.34 |
| Predicates between two topics | 41% (73% of posts have one) | 28% (56% of posts) |
| Implied predicates with words in the post | 70% | 81% |
| Topics with no words (implied) | 15% | 10% |
| Predicates with hedging or irony words | 25% | 29% |
| Earlier edges accounted for; valence agrees | 98.1%; 99.2% | 99.3%; 99.6% |
| Voice: the author's own | 84% (reporting 9%) | 94% |

Every word span is verbatim (100%).

| First labeling against | Topic F1 | Stance valence | Binary predicates F1 |
|---|---|---|---|
| a repeat, edges given | 0.91 | 0.98 | 0.70 |
| a labeling without the edges | 0.80 | 0.91 | 0.57 |

1. **Most of the network is in the words.** Stated predicates always have words, implied ones 70 to 81% of the
   time; one topic in seven to ten has none. The parser's word-level supervision exists for most of the graph.
2. **Posts relate two topics often**: 28 to 41% of predicates, in most posts. The topic-to-topic arcs the parser
   leaves latent can be supervised.
3. **The earlier edges steer the labeling.** Without them topic agreement falls from 0.91 to 0.80 and valence from
   0.98 to 0.91, so the 98 to 99% agreement with the earlier edges is partly anchoring. A relabel with the edges
   given keeps the old graph as its stance layer; a blind relabel is a second, independent reading.

The first blind pass was invalid: each post's blind copy shared a call with its repeat and was copied from it
(binary predicates identical in 199 of 200 posts). posts() now puts the blind copies after every repeat; the 200
blind items were labeled again in their own calls (55 of 200 identical) and the table above uses those.

## The network labels on MHS

*experiments/network_labels.py label --domain mhs, 2026-12-28 on the subscription lane (4,108 calls, $747 notional,
$18 per 1,000 posts, 12 hours at six workers; check --run mhs, results/exp6/network_labels_mhs.json).*

Every MHS comment (39,565) labeled the pilot's way, earlier edges given, in a seeded random order; the pilot's 500
reused; the 825 comments with no own edge shown "earlier edges: none". Then 2,000 of them again without the edges,
in calls of their own.

| | Pilot (500 MHS) | All of MHS |
|---|---|---|
| Topics, predicates per post | 2.66, 3.34 | 2.64, 3.23 |
| Predicates between two topics | 28% (56% of posts) | 30% (57% of posts) |
| Implied predicates with words in the post | 81% | 80% |
| Topics with no words (implied) | 10% | 9% |
| Predicates with hedging or irony words | 29% | 32% |
| Earlier edges accounted for; valence agrees | 99.3%; 99.6% | 99.2%; 99.6% (85,359 edges) |
| Voice: the author's own | 94% | 93% |

Word spans verbatim: 99.99%. Topics: protected groups 28%, individuals 28%, abstract ideas 10%, institutions 7%,
political groups 5%, places 5%, the author's in-group 5% (in 13% of comments). Devices: literal 67%, irony 6%,
metaphor 5%, joke 4%, question 4%, coded term 3%, other 10%.

| Without the edges against with them | Topic F1 | Stance valence | Binary predicates F1 | Their words (Jaccard) |
|---|---|---|---|---|
| All of MHS (2,000 comments) | 0.82 | 0.91 | 0.65 | 0.76 |
| All of Latent Hatred (2,000 posts) | 0.82 | 0.91 | 0.61 | 0.78 |
| Pilot, MHS (100 comments) | 0.79 | 0.91 | 0.57 | 0.81 |
| Pilot, MHS, a repeat with the edges (the noise floor) | 0.89 | 0.99 | 0.70 | 0.81 |

The pilot holds at scale. The edges steer which topics are named and how the author stands toward them (0.82 and
0.91 against a repeat's 0.89 and 0.99) more than the predicates between topics (0.65 against 0.70); Latent Hatred's
20,382 posts, labeled the same way with their edges given and 2,000 blind, agree with MHS on every column. These labels
are the next grammar round's word-level teacher.

## The target map pass

*experiments/node_inventory.py map_all and extend, 2026-12-27 on the subscription lane (956 calls, $48 notional).*

Every target string no node held and no map pass had seen (37,883 names, 43,531 edges, every edge of the three
corpora and the re-graphs, not only hostile own edges) was assigned against the inventory; the names still on no
node with five or more edges went to the extend step, which added 341 nodes (233 individuals, 48 abstract ideas, 23
institutions, 14 protected groups, 14 of type none, 9 political groups). The inventory has 950 nodes with the nine
other:<type> buckets. Edges on a named node, before 54 to 70%:

| Latent Hatred | re-graphs | MHS | D3CODE |
|---|---|---|---|
| 86.5% | 84.3% | 83.0% | 78.9% |

By type: protected groups 98%, criminal categories 96%, political groups 86%, institutions 83%, individuals 81%,
abstract ideas 70%, none 30%. Neutral edges are placed least (71 to 75%). These are the node memory's labels for the
parser (the link head's targets).

## Reproduce

```
uv run python experiments/word_graph.py data
uv run python experiments/word_graph.py words
uv run python experiments/word_graph.py fit --configs text,opus_text --seeds 5
uv run python experiments/word_graph.py fit --configs wg_l0,wg_l01,wg_l03,wg_l1 --seeds 5 --save
uv run python experiments/word_graph.py fit --configs words_l01 --seeds 5 --save
uv run python experiments/word_graph.py fit --configs tree_l01 --seeds 5 --save
uv run python experiments/word_graph.py fit --configs chart_l01 --seeds 5 --save
uv run python experiments/word_graph.py compare
uv run python experiments/word_graph.py parse --config wg_l01 --seed 0
uv run python experiments/word_graph.py show --config chart_l01 --seed 0
uv run --extra llm python experiments/network_labels.py pilot
uv run python experiments/network_labels.py check
```
