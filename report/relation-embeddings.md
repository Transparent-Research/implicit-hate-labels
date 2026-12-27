# Relation embeddings and the graph's structure

Status: in progress, started 2026-12-26 on the plan in NEXT.md ("Relation embeddings and the graph's structure").
Closed 2026-12-27 except experiment 4. Done: the audit of what the models read, the relation inventory (all five
passes), experiment 0 with the canonical relations, the MHS joint-model arms (sources, context, phrase encoders,
canonical relations, the relation x target term, ablations; five seeds each), the same arms on D3CODE, and the
Latent Hatred edge-set suite of experiments 1 and 3 (three seeds). Not run: experiment 4 (pretraining on masked
relations, re-graph pairs and stage-3 statements, label curves, retrieval); the word-to-graph parser of NEXT.md
takes up its question, an encoder trained against the graph, at the level of the words.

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
| + canonical relations: hostile own edges by relation family, and the 100 most frequent relations (train split) | 136 | 0.846 | 0.858 | +0.0066 | [+0.001, +0.012] [+0.001, +0.011] [+0.002, +0.013] |
| all of the above | 327 | 0.856 | 0.867 | +0.0157 | [+0.007, +0.021] [+0.008, +0.022] [+0.011, +0.025] |

The probit gains more (+0.019 with everything, every seed above zero). In the stack with the fine-tuned text model,
text + the all-columns XGBoost reaches 0.908 AUC and 81.2 macro-F1 against 0.905 and 80.9, +0.003 [-0.000, +0.005],
[+0.001, +0.007], [+0.001, +0.006]; with the canonical columns alone +0.001, the intervals across zero.

1. **The histogram loses graph-only signal; the canonical relations, the supportive edges and the target are most of
   it.** Everything put back raises XGBoost by 0.016 AUC and the probit by 0.019. The canonical relations are the
   largest single part (+0.007, every seed above zero), then supportive edges (+0.006: the 45 columns score "casts
   as unfairly accused" at white people as nothing) and the target nodes (+0.005). Neutral edges, counts beyond
   presence and the quoted speakers' edges add nothing.
2. **Beside the text model it is a third of a point.** The fine-tuned model reads most of the words the dropped
   columns describe.

## 2 and 3. The edge encoder in the MHS joint model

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
| es_full_ft: es_full, ModernBERT-base fine-tuned on the phrases through the ratings | 0.3852 | 0.3952 | -0.0043 [-0.0061, -0.0025] | -0.003 -0.004 -0.004 -0.010 -0.000 |
| es_phrase_only: no target node | 0.3883 | 0.4015 | -0.0012 [-0.0029, +0.0004] | -0.001 -0.002 -0.000 -0.004 +0.002 |
| es_node_only: no phrase | 0.4055 | 0.4243 | +0.0160 [+0.0136, +0.0182] | +0.018 +0.012 +0.016 +0.014 +0.019 |
| es_types_only: neither (carriage, valence, type, source) | 0.4195 | 0.4442 | +0.0300 [+0.0274, +0.0327] | +0.029 +0.032 +0.028 +0.024 +0.037 |
| es_canon: es_full + the canonical relation and family | 0.3882 | 0.3997 | -0.0013 [-0.0034, +0.0007] | -0.000 -0.004 +0.003 -0.008 +0.003 |
| es_canon_no_node: es_canon without the node | 0.3883 | 0.4016 | -0.0012 [-0.0034, +0.0009] | -0.001 -0.001 -0.000 -0.008 +0.005 |
| es_canon_only: node + canonical relation, no phrase | 0.3898 | 0.4021 | +0.0003 [-0.0019, +0.0025] | -0.001 -0.002 +0.006 -0.007 +0.006 |
| es_canon_bilinear: es_canon + the factorized relation x target term | 0.3922 | 0.4038 | +0.0027 [+0.0005, +0.0049] | +0.002 +0.001 +0.005 -0.002 +0.007 |
| es_canon_context: es_canon + attention | 0.3891 | 0.3991 | -0.0004 [-0.0028, +0.0022] | -0.000 -0.002 +0.003 -0.009 +0.007 |
| es_canon_bilinear_context | 0.3901 | 0.4003 | +0.0006 [-0.0020, +0.0031] | -0.002 -0.002 +0.005 -0.005 +0.007 |
| es_canon_e5: es_canon, e5 phrases | 0.3876 | 0.3985 | -0.0019 [-0.0041, +0.0002] | +0.000 -0.004 -0.000 -0.008 +0.003 |

Matched against es_full (the same encoder, one part changed), votes together: no target node +0.0016 [+0.0003,
+0.0030], no phrase +0.0188 [+0.0167, +0.0210], neither +0.0328 [+0.0303, +0.0354]; e5 phrases -0.0024 [-0.0039,
-0.0008]; the fine-tuned phrase encoder -0.0015 [-0.0031, +0.0001]; context -0.0015 [-0.0033, +0.0003] (-0.0038
[-0.0059, -0.0017] each vote alone); the canonical relation and family +0.0015 [-0.0006, +0.0036]. Against es_canon:
the relation x target term +0.0040 [+0.0025, +0.0056], the canonical relation in place of the phrase +0.0016
[+0.0002, +0.0030], context +0.0009 [-0.0010, +0.0031]. Quoted speakers' edges against own edges only: -0.0017
[-0.0026, -0.0009].

1. **The relation phrase carries the edge weight; the target node adds a little beside it.** Of the 0.033 nats the
   edges' content is worth over their type, the phrase alone recovers 0.031 and the node alone 0.014; dropping the
   node from the full encoder costs 0.0016, dropping the phrase 0.019. The phrase usually names its target's role
   ("casts as invaders", "insults with an anti-gay slur"), and the target's type is still there.
2. **A better phrase embedding helps more than context does.** The same encoder reading the phrases through a
   sentence-embedding model (e5-large, trained for similarity) in place of ModernBERT-large's mean pool gains
   0.0024 nats over the same encoder (0.005 over the base), four seeds of five. ModernBERT-base fine-tuned on the
   phrases through the ratings gains 0.0015 over the same encoder (the interval touches zero) and 0.0043 over the
   base: no better than the frozen sentence-embedding model, at 3,700 times the parameters.
3. **Edges in context help a little.** Attention over the comment's edges gains 0.004 over the base and 0.0015 over
   the same encoder without it (0.004 when each vote is scored alone); quoted speakers' edges and the source add
   0.002.
4. **Canonical relations add nothing beside the phrase, and the relation x target term costs.** The canonical
   relation and family on top of the phrase are 0.0015 worse (interval across zero); in place of the phrase, 0.0016
   worse; on top of e5 phrases, 0.003 worse on average (0.3876 against 0.3843). The 439 relations are a coarser copy
   of what the phrase embedding carries, and their embeddings add parameters to fit. The factorized relation x target
   term costs 0.004: the interaction is not there to find at this sample size, or the node embedding is too thin to
   carry it (54 to 70% of edges sit on a named node).

## D3CODE

The same arms on D3CODE's offensiveness ratings (relation_joint.py --corpus d3code, its priors; base 0.4918):

| Arm | Votes together | Paired against base, together |
|---|---|---|
| es_types_only | 0.4899 | -0.0019 [-0.0027, -0.0010] |
| es_full_e5 | 0.4903 | -0.0015 [-0.0024, -0.0006] |
| es_full | 0.4905 | -0.0013 [-0.0021, -0.0004] |
| es_context | 0.4923 | +0.0005 [-0.0006, +0.0016] |
| es_canon | 0.4929 | +0.0012 [+0.0001, +0.0023] |
| es_canon_bilinear | 0.4949 | +0.0031 [+0.0019, +0.0043] |

The edge types alone (carriage, valence, type, source) do as well as anything: the edges' content adds nothing for
offensiveness, as joint-d3code.md found, and canonical relations and the relation x target term cost.

## 1 and 3 on Latent Hatred: the edge-set probit

experiments/edge_set_lh.py: ihl.edgeset.EdgeSetProbit (the edge encoder, a nonlinear read of the non-edge features
chosen on seed-0 validation, a probit) learned from Latent Hatred's labels; 80/10/10, three seeds, graphed test
posts, paired against the 45-column XGBoost. "Stacked" adds the model to the text + XGBoost stack as a third member.

| Model | AUC | Against XGBoost (45 columns) | Stacked, against the stack (0.905) |
|---|---|---|---|
| 45-column probit / XGBoost | 0.837 / 0.851 | | |
| types (carriage, valence, type, source) | 0.851 | +0.0002 | +0.0007 |
| own_full (+ node, phrase; own edges) | 0.854 | +0.0028 | +0.0010 |
| full (+ quoted speakers' edges) | 0.856 | +0.0045, every seed's interval across zero | +0.0011 |
| context (full + attention) | 0.853 | +0.0020 | +0.0015 |
| canon | 0.845 | -0.0066 | +0.0006 |
| canon_only | 0.845 | -0.0067 | +0.0009 |
| canon_bilinear | 0.842 | -0.0091 | +0.0008 |
| canon_bilinear_context | 0.848 | -0.0032 | +0.0015 |
| canon_aux (+ a stage-2 implicit-class head) | 0.845 | -0.0066 | +0.0007 |
| canon_bilinear_aux | 0.841 | -0.0100 | +0.0005 |

Learned from the labels, the edge-set model reads the graph better than the 45-column probit (+0.019 AUC for full)
but no better than XGBoost on the 45 columns, and canonical relations make it worse, the opposite of experiment 0,
where the same relations counted as columns help XGBoost by 0.007. With 17,000 training posts a learned embedding per
relation overfits where a count does not. Beside the fine-tuned text model no edge-set model adds more than 0.0015.

## What it adds up to

Every way of re-embedding the edges, learned from the votes or from the labels, ends within 0.005 nats of the joint
model on MHS and within a point of XGBoost on Latent Hatred. The one gain beside the text model is Latent Hatred's
XGBoost reading the counted canonical relations, supportive edges and nodes (+0.003 AUC in the stack). Discrete
relation labels help a tree model with few examples per phrase and hurt a learned embedding; continuous phrase
embeddings carry the MHS edge weight, and their quality matters more than context or interaction terms. The edge
representation is not where the remaining loss is: the graph and the text meet only in a late sum. NEXT.md's
word-to-graph parser moves the graph into the token representations.

## Not run

Experiment 4: pretraining the encoder on masked canonical relations, the 3,000 re-graph pairs and Latent Hatred
stage 3's implied statements, label curves, and retrieval of the human statements as the human reference for the
edges (experiments/edge_pretrain.py is in place). The per-relation weight readout (relation_joint.py weights).

## Reproduce

```bash
uv run --extra llm python experiments/relation_inventory.py propose      # then map, extend, remap, recheck
uv run python experiments/relation_inventory.py export                   # -> outputs/graphs/edges_relations.parquet
OMP_NUM_THREADS=1 uv run python experiments/histogram_losses.py --seeds 3
uv run python experiments/relation_joint.py data
uv run python experiments/relation_joint.py fit --configs base,es_own,es_full,es_context,es_full_e5,es_node_only,es_phrase_only,es_types_only --seeds 5 --save
uv run python experiments/relation_joint.py fit --configs es_full_ft --seeds 5
uv run python experiments/relation_joint.py data      # again after the inventory's export: the canonical relations
uv run python experiments/relation_joint.py fit --configs es_canon,es_canon_bilinear,es_canon_only,es_canon_no_node,es_canon_context,es_canon_bilinear_context,es_canon_e5 --seeds 5 --save
uv run python experiments/relation_joint.py compare
uv run python experiments/edge_set_lh.py --configs types,own_full,full,canon,canon_only,canon_bilinear,context,canon_bilinear_context,canon_aux,canon_bilinear_aux --seeds 3
uv run python experiments/relation_joint.py --corpus d3code data
uv run python experiments/relation_joint.py --corpus d3code fit --configs base,es_full,es_canon,es_canon_bilinear,es_context,es_full_e5,es_types_only --seeds 5
uv run python experiments/relation_joint.py --corpus d3code compare
```
