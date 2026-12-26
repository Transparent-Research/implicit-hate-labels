# Relation embeddings and the graph's structure

Status: in progress, started 2026-12-26 on the plan in NEXT.md ("Relation embeddings and the graph's structure").
Done: the audit of what the models read, the relation inventory (all five passes), experiment 0, and the MHS
joint-model arms that need no canonical relation (sources, context, phrase encoders, ablations). Pending: the
canonical-relation and relation x target arms on MHS, D3CODE and Latent Hatred; the Latent Hatred edge-set suite on three seeds; the
pretraining and label curves of experiment 4.

## The question

Opus returns every post as a graph: a source, a relation in its own words ("casts as invaders", "mocks the reasoning
of"), a target with its type, whether the relation is stated or implied and how deniable, a valence, and the
post-level dimensions. How much of that graph do the models that read it use, and does an embedding of the
relations, learned and modeled, use more of it?

## What the models read today

| Model | Reads | Never sees |
|---|---|---|
| Latent Hatred crowd query (probit, XGBoost, the stack; graph-vs-text.md) | ihl.graph_features' 45 columns: 28 indicators of (target type x carriage) over hostile own edges, their count, the ordinal dimensions, overtness, form, confidence | the relation phrase, the named target, supportive and neutral edges, how many edges of a type, which edges co-occur, quoted speakers' edges, the free text |
| relation_text.py (edge-weights.md) | + the mean of the hostile own edges' frozen relation embeddings, PCA | +0.006 AUC for the probit, nothing in the stack |
| MHS joint model (joint-rater-edges.md) | per own edge: a learned node embedding, the relation phrase (frozen ModernBERT-large, PCA-128, a linear map), carriage, valence, target type | edges never interact; the source; quoted speakers' edges; the free text |

On Latent Hatred's own edges 68% are hostile, 25% supportive and 7% neutral; half the posts carry two or more hostile
edges; 37% carry hostile and supportive edges together (the in-group/out-group contrast, "casts as unfairly accused"
at white people beside "implies are more racist" at non-white people). On MHS a supportive edge weighs -0.18 to
-0.27 in the joint model, and the 45 columns never see one. Relation phrases are nearly all unique: 98,628 distinct
normalized phrases over 147,898 edges in the three corpora, 60% of edges with a phrase written once. No model
learned a weight per edge from Latent Hatred's labels.

## The relation inventory

experiments/relation_inventory.py, on the subscription lane (llm-labeling's LocalCampaign through graph_local.py),
in the node inventory's pattern:

- **propose**: per valence, Opus read the 700 / 400 / 300 most frequent phrases (hostile / supportive / neutral)
  with edge counts and a seeded sample of 500 / 250 / 200 rarer ones, and proposed families and canonical relations,
  each with a gloss and examples: 371 relations in 49 families (hostile 178 in 21, supportive 104 in 13, neutral 89
  in 15; 359 distinct names, a few listed under two valences with their own glosses). Three calls, $1.37 notional.
- **map**: every (valence, phrase) of the three corpora, 99,271, in chunks of 100 phrases of one valence sorted so
  similar wordings share a chunk, the whole inventory in the system prompt, each phrase to one relation (of any
  valence, its own preferred) or to "other". 992 calls, none failed, 82 minutes, $95.85 notional. It left 1.4% of
  Latent Hatred's edges, 1.1% of MHS's and 1.2% of D3CODE's in "other".
- **extend**: Opus read the 5,884 phrases left in "other" and added 68 relations (27 hostile, 11 supportive, 30
  neutral: "accuses of crimes", "casts as a puppet of", "predicts the downfall of", "seeks contact with"), inside
  existing families or in 7 new ones, appended after the proposed relations so no index moves. Three calls, $0.59.
- **remap**: 7,550 phrases, those left in "other" and the re-graphs' new ones, against the extended inventory. 77
  calls, none failed, $8.70.
- **recheck**: 500 (valence, phrase) pairs drawn in proportion to their edges and mapped again, shuffled into new
  chunks: the same relation for 81%, the same family for 86%. Six calls, $0.44.

The inventory ends at 439 relations in 56 families (424 distinct names), every name used, and leaves 0.55% of
Latent Hatred's edges, 0.36% of MHS's, 0.40% of D3CODE's and 1.3% of the re-graphs' in "other" (neutral edges the
most, 1.5%). The largest families are hostile mockery and ridicule (13,331 edges of the three corpora), criticism and
opposition (12,366), insult (9,822), stereotyping (9,685), slurs (7,214), exclusion and removal (7,137) and threat
framing (6,200), then supportive defense (5,622). The corpora lean differently: "casts as a threat" and "casts as
violent" are Latent Hatred's (1,198 and 1,077 edges against MHS's 797 and 779 on twice the comments), insults and
slurs MHS's.

The target nodes are canonized less completely. The 637-node inventory of small-graph-model.md (with D3CODE's map
pass) places 70% of Latent Hatred's edges on a named node, 65% of MHS's, 61% of D3CODE's and 54% of the re-graphs';
the other 42,366 distinct target strings never went through a map pass and fall to other:<target type>. A third
are individuals (stephen harper, david duke, roy moore), a quarter abstract ideas (white genocide, national
socialism, religious freedom), and some generic pronoun targets ("unspecified 'they'"). A node map pass in the
relation inventory's pattern is open in NEXT.md.

## 0. What the 45 columns drop

experiments/histogram_losses.py. Each arm adds to the 45 columns one thing they drop, from the same graphs of record;
80/10/10 protocol, three seeds, graphed test posts, paired bootstrap against the 45-column model of the same kind
(mean over seeds; the intervals are each seed's 95%).

| Arm | Columns | Probit AUC | XGBoost AUC | XGBoost - 45 columns | per-seed intervals |
|---|---|---|---|---|---|
| 45 columns | 45 | 0.837 | 0.851 | | |
| + supportive own edges by type x carriage | 28 | 0.843 | 0.857 | +0.0055 | [-0.000, +0.009] [+0.001, +0.011] [+0.001, +0.012] |
| + neutral own edges | 28 | 0.838 | 0.852 | +0.0010 | straddle 0 |
| + counts per hostile edge type | 28 | 0.838 | 0.851 | -0.0002 | straddle 0 |
| + quoted speakers' hostile edges by type | 7 | 0.838 | 0.852 | +0.0010 | straddle 0 |
| + the 100 most frequent target nodes (train split) | 100 | 0.845 | 0.856 | +0.0047 | [+0.002, +0.011] [-0.002, +0.008] [+0.000, +0.010] |
| all of the above | 191 | 0.852 | 0.862 | +0.0112 | [+0.003, +0.016] [+0.005, +0.018] [+0.006, +0.020] |

The probit gains more (+0.016 with everything, every seed above zero). In the stack with the fine-tuned text model,
text + the all-columns XGBoost reaches 0.907 AUC and 81.0 macro-F1 against 0.905 and 80.9, +0.002 [-0.002, +0.003],
[-0.000, +0.005], [-0.000, +0.005]. The arm with the canonical relations runs once the inventory's remap is in.

1. **The histogram loses graph-only signal, and the supportive edges and the target are most of it.** Everything put
   back raises XGBoost by 0.011 AUC and the probit by 0.016. Supportive edges are worth half a point by themselves:
   the 45 columns score "casts as unfairly accused" at white people as nothing. Neutral edges, counts beyond presence
   and the quoted speakers' edges add nothing.
2. **Beside the text model it is a fifth of a point.** The fine-tuned model reads the words the dropped columns
   describe.

## 2 and 3. The edge encoder in the MHS joint model (arms without canonical relations)

experiments/relation_joint.py: the joint model of joint-rater-edges.md with one rater dimension and the comment
effect read from the graph (rater_scalar+comment, its priors), its edge embedding replaced by ihl.edgeset's
EdgeEncoder, one part at a time. Five seeds of the 70/10/20 comment split; vote NLL per rating averaged per test
comment, the comment's votes together, and each vote alone; paired over test comments, pooled over seeds.

| Arm | Votes together | Each vote alone | Paired against base, together | Per seed |
|---|---|---|---|---|
| base: the joint model as reported, refitted | 0.3895 | 0.4018 | | |
| es_own: the edge encoder, same parts, own edges | 0.3884 | 0.4010 | -0.0011 [-0.0024, +0.0002] | +0.002 -0.002 -0.000 -0.005 +0.000 |
| es_full: + quoted speakers' edges, source one-hot | 0.3867 | 0.3986 | -0.0028 [-0.0043, -0.0014] | +0.000 -0.006 -0.001 -0.007 -0.001 |
| es_context: es_full + two attention layers over the edges and a post token | 0.3851 | 0.3948 | -0.0044 [-0.0064, -0.0023] | -0.006 -0.005 -0.004 -0.005 -0.001 |
| es_full_e5: es_full, phrases through multilingual-e5-large | **0.3843** | 0.3951 | **-0.0052 [-0.0070, -0.0033]** | -0.002 -0.005 -0.006 -0.010 -0.003 |
| es_full_ft: es_full, ModernBERT-base fine-tuned on the phrases (one seed so far) | 0.3773 (seed 0) | 0.3860 | -0.0032 (seed 0) | |
| es_phrase_only: no target node | 0.3883 | 0.4015 | -0.0012 [-0.0029, +0.0004] | |
| es_node_only: no phrase | 0.4055 | 0.4243 | +0.0160 [+0.0136, +0.0182] | |
| es_types_only: neither (carriage, valence, type, source) | 0.4195 | 0.4442 | +0.0300 [+0.0274, +0.0327] | |

Matched against es_full (the same encoder, one part changed), votes together: no target node +0.0016 [+0.0003,
+0.0030], no phrase +0.0188 [+0.0167, +0.0210], neither +0.0328 [+0.0303, +0.0354]; e5 phrases -0.0024 [-0.0039,
-0.0008]; the fine-tuned phrase encoder -0.0035 [-0.0068, -0.0002] (seed 0); context -0.0015 [-0.0033, +0.0003]
(-0.0038 [-0.0059, -0.0017] each vote alone). Quoted speakers' edges against own edges only: -0.0017 [-0.0026,
-0.0009].

1. **The relation phrase carries the edge weight; the target node adds a little beside it.** Of the 0.033 nats the
   edges' content is worth over their type, the phrase alone recovers 0.031 and the node alone 0.014; dropping the
   node from the full encoder costs 0.0016, dropping the phrase 0.019. The phrase usually names its target's role
   ("casts as invaders", "insults with an anti-gay slur"), and the target's type is still there.
2. **A better phrase embedding helps more than context does.** The same encoder reading the phrases through a
   sentence-embedding model (e5-large, trained for similarity) in place of ModernBERT-large's mean pool gains
   0.0024 nats over the same encoder (0.005 over the base), four seeds of five; the phrase encoder fine-tuned
   through the ratings gains 0.0035 on its one seed so far.
3. **Edges in context help a little.** Attention over the comment's edges gains 0.004 over the base and 0.0015 over
   the same encoder without it (0.004 when each vote is scored alone); quoted speakers' edges and the source add
   0.002.

## Pending

The canonical-relation arms (es_canon, es_canon_only, es_canon_bilinear, the context combinations, e5 with canonical
relations) on MHS and D3CODE; the Latent Hatred edge-set suite of experiments 1 and 3 on three seeds (seed-0
validation chose a nonlinear read of the non-edge features, x_hidden 64; on seed 0 the edge-set model reached the
45-column XGBoost, 0.855 to 0.857 test AUC, and attention overfit by epoch 3); the canonical arm of experiment 0;
and experiment 4 (pretraining on masked relations, re-graph pairs and Latent Hatred stage 3's implied statements,
label curves, and retrieval of the human statements as the human reference for the edges).

## Reproduce

```bash
uv run --extra llm python experiments/relation_inventory.py propose      # then map, extend, remap, recheck
uv run python experiments/relation_inventory.py export                   # -> outputs/graphs/edges_relations.parquet
OMP_NUM_THREADS=1 uv run python experiments/histogram_losses.py --seeds 3
uv run python experiments/relation_joint.py data
uv run python experiments/relation_joint.py fit --configs base,es_own,es_full,es_context,es_full_e5,es_node_only,es_phrase_only,es_types_only --seeds 5 --save
uv run python experiments/relation_joint.py fit --configs es_full_ft --seeds 5
uv run python experiments/relation_joint.py compare
uv run python experiments/edge_set_lh.py --configs types,own_full,full,canon,canon_only,canon_bilinear,context,canon_bilinear_context,canon_aux --seeds 3
uv run python experiments/relation_joint.py --corpus d3code data      # then fit, compare
uv run python experiments/edge_pretrain.py pretrain --encoders ssl,mhs_ssl --seeds 3
uv run python experiments/edge_pretrain.py curve --seeds 3
uv run python experiments/edge_pretrain.py retrieve --seeds 3
```
