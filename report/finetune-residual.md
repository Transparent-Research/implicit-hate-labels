# The fine-tuned backbone as the joint model's text residual

*experiments/finetune_residual.py; numbers in results/exp5/finetune_residual.json. Written 2026-12-30.*

## The question

The best vote model in this repository reads Opus's edges through the joint rater model beside a frozen text
residual (ModernBERT-large's cached embedding through a small net): 0.358 nats per vote
([joint-rater-edges.md](joint-rater-edges.md)). The backbone fine-tuned on the votes alone, with no graph, reaches
0.362 ([graph-heads.md](graph-heads.md), the control arm). Four thousandths apart, and the two text sides differ, so
the comparison did not say whether the edges add anything beside a text model trained on the same votes. NEXT.md's
item 1 asks that directly: put the fine-tuned backbone in as the joint model's residual and keep Opus's edges. If the
edges still add, the graph beats the fine-tune and explains it; if not, it matches it with every rating explained by
named edges.

## Setup

The five saved control models of graph-heads.md (one per seed, each fine-tuned from layer 14 on its seed's training
votes through a joint rater model with a mean-pooled text residual, no graph) are run once over all 39,565 comments;
the mean-pooled final state per comment (1,024 dimensions) replaces the frozen embedding in the joint model. Two
arms per seed, fitted as every joint model (Adam, early stopping on validation, the 70/10/20 split of the same seed):

- **ft_text+comment**: Opus's own edges (inventory node, relation phrase, carriage, valence, target type, a weight
  per edge scaled by the rater's axis) + the 16 dimensions + the fine-tuned residual + one rater axis + threshold + the
  comment effect: the headline joint model with the residual swapped.
- **ft_text_only+comment**: the fine-tuned residual alone (no edges, dimensions zeroed) + axis + threshold + a global
  comment effect: the control's own head refitted through this code path, which checks that the residual carries
  what the control carried.

Paired over test comments (3+ raters), pooled over five seeds, against the control's saved per-comment losses and
against the joint model with the frozen residual; the bootstrap resamples comments once for all seeds, since the
seeds' test splits overlap.

## Results

Vote NLL per rating averaged per comment, votes together, mean (sd) over five seeds:

| Model | Text side | Edges | Vote NLL | Each vote alone |
|---|---|---|---|---|
| Joint model, graph only (joint-rater-edges.md) | none | Opus | 0.390 (0.006) | 0.402 |
| Control: backbone fine-tuned on the votes (graph-heads.md) | fine-tuned, its own head | none | 0.362 (0.005) | 0.367 |
| ft_text_only+comment | fine-tuned residual | none | 0.362 (0.005) | 0.367 |
| Joint model + frozen text residual (joint-rater-edges.md) | frozen | Opus | 0.358 (0.006) | 0.362 |
| **ft_text+comment** | **fine-tuned residual** | **Opus** | **0.351 (0.005)** | **0.354** |

Paired differences, 95% intervals, every seed below zero unless noted:

| Difference | Mean [95%] | Per seed |
|---|---|---|
| ft_text+comment against the control | -0.011 [-0.014, -0.009] | -0.012, -0.012, -0.011, -0.013, -0.009 |
| ft_text+comment against ft_text_only+comment (the edges' share beside the fine-tuned residual) | -0.011 [-0.014, -0.009] | -0.012, -0.011, -0.012, -0.013, -0.009 |
| ft_text+comment against the joint model with the frozen residual | -0.007 [-0.009, -0.006] | -0.008, -0.009, -0.010, -0.009, -0.001 |
| ft_text_only+comment against the control (the residual carries the control) | -0.000 [-0.001, +0.001] | straddles zero on every seed |
| Joint model with the frozen residual against the control | -0.004 [-0.007, -0.001] | -0.005, -0.003, -0.001, -0.004, -0.007 |

## Reading

1. **The edges add beside a text model trained on the same votes.** With the fine-tuned backbone as its residual,
   the joint model is 0.011 nats per vote below the fine-tune on every seed, and the whole of that is the edges and
   dimensions (the residual alone reproduces the control to within 0.0002). The graph beats the fine-tune and
   explains it: every rating is a sum of named edges with the pool's weights, a rater's position and threshold, and a
   residual that is now the best text model available.
2. **The fine-tuned residual is worth 0.007 over the frozen one** inside the joint model, less than the 0.011 the
   edges are worth beside it. The two gains stack: 0.351 is the best vote model in the repository, 0.007 below the
   previous best.
3. **The caveat is the backbone's provenance.** The control was fine-tuned on each seed's training votes through a
   joint rater model of its own (a rater axis and thresholds), so its residual has already absorbed what a text
   model can of those raters. That is the fair comparison the item asked for, and it is why the residual alone
   equals the control; it also means the edges' 0.011 is measured against the strongest text side this repository
   has, not against a generic embedding.

## What is open

- A backbone fine-tuned jointly with the edges (the graph heads of graph-heads.md were a different thing: the
  network labels as word-level supervision). Here the backbone never saw the edges; a joint fine-tune might move
  the 0.351.
- The same swap on D3CODE and Wikipedia Talk, once their text models exist.
