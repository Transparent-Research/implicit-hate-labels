# implicit-hate-labels

*Working name.*

## Results so far

**Rater ideology changes which edges count** ([report/rater-ideology.md](report/rater-ideology.md)). On all
52,577 Measuring Hate Speech ratings of the 3,417 graphed comments, with a comment effect and a rater
intercept in the model, per step toward liberal on the seven-step ideology scale:

- Deniable implied hostility toward a protected group counts more for liberal raters (+0.05 to +0.06 probit, z 3.0 to 3.4).
- Political extremism counts more for liberal raters (+0.08 to +0.10).
- Hostility toward institutions and abstract ideas counts more *against* hate for liberal raters (−0.08 to −0.12 and −0.05 to −0.07).
- The mildest harm pathway counts more for conservative raters (−0.14 to −0.17).
- Hostility toward criminal categories ("illegals") has no ideological gradient (+0.01, z 0.3).

The effect is real (two training splits agree; no rater-shuffled permutation matches it) and small (0.0003
nats per held-out rating), and it does not yet carry over to new comments: it rests on the 70 linking
comments that every rater cohort rated.

**The graph adds to the best text model on Latent Hatred** ([report/graph-vs-text.md](report/graph-vs-text.md)).
On the 3,985 graphed test posts (implicit hate against not hate), AUC / macro-F1:

| Model | AUC | macro-F1 |
|---|---|---|
| ModernBERT-large fine-tuned on the full train split (12,234 posts) | 0.880 | 0.786 |
| Graph only (45 features, XGBoost), cross-validated on ~3,200 posts | 0.840 | 0.751 |
| ModernBERT-large fine-tuned on the same ~3,000 posts | 0.834 | 0.739 |
| Fine-tuned logit + graph, probit | **0.897** | **0.806** |

With equal training data the graph matches a fine-tuned encoder; stacked on the fine-tuned model it adds
0.017 AUC [0.012, 0.023] and 0.02 macro-F1. The literature's best on this corpus is 81.9 macro-F1
(AmpleHate, 2025) on a different split; that comparison is in the report.

**Predicting the graph from text needs fine-tuning, and follows a curve, not a threshold**
([report/graph-everything-plan.md](report/graph-everything-plan.md)). On the 7,712 graphed posts, frozen
ModernBERT-large embeddings with one logistic regression per feature get 6.5 of 45 features wrong per post
and do not improve from 500 to 6,000 training graphs; implied edges stay near chance, and the predicted
graph predicts the crowd label worse than the text alone (AUC 0.727 against 0.828 for the LLM's graph). A
fine-tuned ModernBERT-large with one head per feature gets 4.5 wrong at 6,114 graphs and loses about 0.55
per doubling (implied-edge AUC 0.52 → 0.76 from 1,000 to 6,000). The hardest feature is the method's core,
deniable implied hostility toward protected groups (AUC 0.63 with 228 positives). Perplexity, n-gram
uniqueness and near-duplicate similarity route no better than random, and only 1.3% of ungraphed posts
are near duplicates of a graphed one. Graphing the rest costs about $405 on Opus 5.5 Batch or 14 hours on
the subscription lane.

Three experiments on implicit hate speech:

1. **Predicting disagreement.** Can a classifier predict when human raters will split? Point-mass,
   soft-label, beta-binomial and probit heads on Measuring Hate Speech.
2. **LLM labels in place of human ones.** ModernBERT-large trained on human labels, on an LLM's labels,
   and on LLM labels after relabeling rounds, all scored against human labels on Latent Hatred.
3. **Robustness.** Recall and false-positive changes under misspelling, paraphrase and coded
   substitution.

## Setup

```bash
uv sync                      # add --extra llm for experiment 2
uv run python scripts/check_gpu.py --encoder
uv run pytest
```

On Linux, torch installs from PyTorch's CUDA 13.0 index; elsewhere from PyPI. Experiments use the GPU
when one is available and the CPU otherwise. Set `IHL_DEVICE=cpu` to force the CPU.

## Data rules

- **Latent Hatred** (ElSherief et al., 2021) is distributed by its authors after a survey:
  https://github.com/SALT-NLP/implicit-hate. This repository does not redistribute it. Request access,
  then set `LATENT_HATRED_DIR` in `.env`.
- **Measuring Hate Speech** (Kennedy et al., 2020; CC-BY-4.0) downloads from Hugging Face.
- No post text, and no generated or perturbed text, is committed: not in results, logs or test fixtures.
  Results are aggregates.

## License

MIT
