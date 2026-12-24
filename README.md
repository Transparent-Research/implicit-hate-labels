# implicit-hate-labels

*Working name.*

## Results so far

**Both corpora are fully graphed** ([report/labeling-progress.md](report/labeling-progress.md)). Every Latent
Hatred post (20,391 in the binary task plus 1,089 explicit) and every one of Measuring Hate Speech's 39,565
comments has an Opus 5.5 graph, with 35 audited rounds (12 Latent Hatred, 23 MHS) drawn by dqp, finished 2026-12-23
with no failed call. In every routed round the predictor's ranking found the hardest fifth of the pool, and its
level ran low by 0.2 to 0.5 wrong features until the last census, where predicted and actual met (1.48 / 1.47);
one linear map fitted on the audits corrects it to about 0.2 per round. Refitting on a census of a pool's easiest
residue made the holdout worse in three of four stages and helped only the census's own domain in the fourth.
The predictor ends at 3.82 wrong of 45 on its holdout (MHS 3.24, Latent Hatred 4.28, against the LLM's own repeat
disagreement of 3.3).

**Asked what the crowd said, Opus beats its own graph read by a crowd-fitted query; a fine-tuned text model beats
every zero-label system; the stack beats everything** ([report/final-assessment.md](report/final-assessment.md)).
On the 3,985 graphed posts of Latent Hatred's seed-0 test split, against the crowd's label: Opus 5.5 giving its own
verdict under the study's decisions AUC 0.810 / macro-F1 0.725; its v8 graph read by a probit fitted on 16,000 crowd
labels 0.836 / 0.748; Opus told who the annotators were and asked what their majority said 0.857 / 0.764, ahead of
the query by 0.021 AUC [0.010, 0.032] with no labels and landing on the crowd's base rate exactly; fine-tuned
ModernBERT-large 0.880 / 0.786; the text + graph stack 0.897 / 0.806. The question asked matters more than the
graph; the graph's case is reuse (query, rater types, severity, robustness), not accuracy over the model that drew
it. On MHS, asked how many annotators would call 2,000 test comments hate speech, Opus's estimate ties its graph read
by a fitted query (AUC against the majority 0.858 and 0.859; Spearman with the IRT severity 0.833 and 0.830) and
embeddings + graph beat both (0.908 and 0.856).

**MHS from the graph: the aleatoric probit family extends to severity and to XGBoost**
([report/mhs-graph-heads.md](report/mhs-graph-heads.md)). On experiment 1's splits and test comments (five seeds),
45 graph features through a boosted grouped probit predict the votes as well as boosted frozen embeddings (0.421
against 0.419 nats per vote) and below the best embedding head (0.394); embeddings + graph reach 0.396 and predict
which comments split clearly better (split AUC 0.793 against 0.770), and with the rater's leak-free severity at the
rating level 0.383, the best vote model here. A new ordered probit over no / unclear / yes (comment latent, shared
cutpoints) has a latent that orders comments with the dataset's IRT hate speech score at Spearman 0.80 from the
graph alone; a heteroscedastic Gaussian on that score reaches MAE 0.94 / Pearson 0.81 on every test comment from
embeddings + graph with no fine-tuning (0.84 / 0.87 on comments with three or more raters), against 0.861 / 0.839
published for a fine-tuned RoBERTa-Large.

**A judge can be read from their ratings, slowly, and the comment is worth four times the judge**
([report/judge-inference.md](report/judge-inference.md)). With the three MHS rater types fitted on 80% of raters, a
held-out rater's type posterior from all their 6 to 21 other ratings is worth 0.017 nats per rating over the pool
prior (0.024 with the shared comment term); it reaches a largest probability of 0.71 after 12 ratings and is stable
for 90% of raters by then, little moved by three. Knowing what the comment's other raters said is worth 0.062
nats. With the raters' types left latent, a hundred linked raters pin each of a pool's type shares to about 0.06
to 0.09, three hundred to 0.04 to 0.05; Latent Hatred's majority labels, with no rater ids, cannot pin them at all (report/lh-type-pool.md), and it releases no per-judge votes, so the
inference runs on MHS only.

**Rater ideology changes which edges count** ([report/rater-ideology.md](report/rater-ideology.md)). On all
52,577 Measuring Hate Speech ratings of the 3,417 graphed comments, with a comment effect and a rater
intercept in the model, per step toward liberal on the seven-step ideology scale:

- Deniable implied hostility toward a protected group counts more for liberal raters (+0.05 to +0.06 probit, z 3.0 to 3.4).
- Political extremism counts more for liberal raters (+0.08 to +0.10).
- Hostility toward institutions and abstract ideas counts more *against* hate for liberal raters (-0.08 to -0.12 and -0.05 to -0.07).
- The mildest harm pathway counts more for conservative raters (-0.14 to -0.17).
- Hostility toward criminal categories ("illegals") has no ideological gradient (+0.01, z 0.3).

The effect is real (two training splits agree; no rater-shuffled permutation matches it) and small (0.0003
nats per held-out rating), and it does not yet carry over to new comments. Refitted on 75,948 ratings of the
10,417 graphed comments after the routed rounds, every sign holds with standard errors a quarter smaller (deniable
implied hostility +0.04, z 3.1 to 3.2; institutions -0.05 to -0.06, z 2.6 to 3.6), no permutation null reaches the
observed effect on either holdout, and the gain on held-out ratings is 0.0011 nats.

**Rater types over the graph are real but mostly not ideological** ([report/rater-types.md](report/rater-types.md)).
On all 7,912 MHS raters and 75,948 ratings of 10,417 graphed comments, types with their own edge weights predict
held-out ratings and held-out comments better than types that differ only in threshold (0.5170 against 0.5180 and
0.4351 against 0.4378 nats per rating; one query 0.5287 and 0.4485). Three types carry to new comments: a mainstream
query (72%), one weighting empathy stance less and mobilization and extremism more (13%), and the readiest to call
hate (15%), each nearly flat across ideology. Gender adds nothing. With only the 300 drawn raters (5,069 ratings),
edge-weight types had overfitted past two types.

**Latent Hatred's crowd is not a mixture of MHS rater types, and a pool's type shares cannot be read from majority
labels** ([report/lh-type-pool.md](report/lh-type-pool.md)). Two raters of one MHS comment correlate about 0.6 on
the probit scale beyond what the graph explains (comment term sigma 1.24 to 1.28), and a model of majority-of-three
labels needs that term: without it a recovery test on MHS drops the mainstream type altogether. With it the type
shares come back to about 0.05 on simulated labels at Latent Hatred's size, but not from real MHS majorities (0.44 to
0.48 for the least ready type against 0.20). On Latent Hatred (five seeds) MHS's three types with a fitted pool and
shift reach test NLL 0.530 and AUC 0.783, against 0.480 and 0.828 for a probit on the same 13 graph features. Under
MHS's shares, which type a worker is carries 8% of a single vote's variance on a Latent Hatred post and the shared
comment term 32%; the types part most on threatening, ironic and inferiority posts, a reading carried from MHS
that Latent Hatred cannot score.

**The graph adds to the best text model on Latent Hatred** ([report/graph-vs-text.md](report/graph-vs-text.md)).
On the 3,985 graphed test posts (implicit hate against not hate), AUC / macro-F1:

| Model | AUC | macro-F1 |
|---|---|---|
| ModernBERT-large fine-tuned on the full train split (12,234 posts) | 0.880 | 0.786 |
| Graph only (45 features, XGBoost), cross-validated on ~3,200 posts | 0.840 | 0.751 |
| ModernBERT-large fine-tuned on the same ~3,000 posts | 0.834 | 0.739 |
| Fine-tuned logit + graph, probit | **0.897** | **0.806** |

With equal training data the graph matches a fine-tuned encoder; stacked on the fine-tuned model it adds
0.017 AUC [0.012, 0.023] and 0.02 macro-F1. On the literature's 80/10/10 protocol (three seeds, graph models
trained on 7,200 to 9,000 train-split graphs from the routed rounds), text + graph reaches 80.0 macro-F1 (sd 0.3)
against 78.3 for the text model, above every published system on that protocol except AmpleHate's 81.9; the graph
alone with that many graphs stays 0.04 AUC below the text model.

**Predicting the graph from text needs fine-tuning, and follows a curve, not a threshold**
([report/graph-everything-plan.md](report/graph-everything-plan.md)). On the 7,712 graphed posts, frozen
ModernBERT-large embeddings with one logistic regression per feature get 6.5 of 45 features wrong per post
and do not improve from 500 to 6,000 training graphs; implied edges stay near chance, and the predicted
graph predicts the crowd label worse than the text alone (AUC 0.727 against 0.828 for the LLM's graph). A
fine-tuned ModernBERT-large with one head per feature gets 4.5 wrong at 6,114 graphs and loses about 0.55
per doubling (implied-edge AUC 0.52 -> 0.76 from 1,000 to 6,000). The hardest feature is the method's core,
deniable implied hostility toward protected groups (AUC 0.63 with 228 positives). Perplexity, n-gram
uniqueness and near-duplicate similarity route no better than random, and only 2.3% of ungraphed posts
are near duplicates of a graphed one. Graphing the rest costs about $405 on Opus 5.5 Batch or 14 hours on
the subscription lane.

**The LLM's noise floor is 3.3 of 45 features, low effort is free, and drafts do not anchor it**
([report/pilot-floor.md](report/pilot-floor.md)). Re-graphing 96 posts on the subscription lane through llm-labeling's
`LocalCampaign`: Opus 5.5 disagrees with its own earlier graphs on 3.28 of 45 features [2.79, 3.77]; at `effort low` 3.46
with 39% fewer output tokens; Sonnet 5.5 4.21; the local predictor 5.51 on the same posts. Patch mode (Opus corrects a
draft) saves 15% of output tokens and keeps only 6 to 8% of errors injected into the draft, while a 90%-right draft
raises agreement to 2.41. `dqp calibrate` on 68,760 predictor feature verdicts against the LLM's graphs: agreement
0.893, calibrated by confidence decile; routing by predicted error leaves 1.82 wrong at a 50% LLM budget against 2.41
random. Twelve routed rounds of 1,000 posts, drawn by `dqp draw` by predicted-error quintile and alternating Latent
Hatred with MHS comments of three or more raters, replaced the graph-everything pass ([report/routed-rounds.md](report/routed-rounds.md)):
19,712 graphs of record, the predictor at 4.17 wrong of 45 on a fixed holdout (from 4.86), implied-edge AUC 0.82 (from
0.735), routing at a 50% budget leaving 1.54 wrong against 2.09 random. In all twelve rounds the predictor's ranking of
the ungraphed posts was right and its level was overconfident by 0.2 to 0.7 features, a gap the holdout calibration
cannot see and the routed audits measure. Pooling fourteen audits, that gap is a near-uniform tenth in every stratum
on both corpora with no trend across rounds; a per-stratum ratio fitted on the other rounds predicts a held-out round
three times more accurately than no correction, and the draw now carries the corrected cost (`audit_calibration.py`).

Three experiments on implicit hate speech:

1. **Predicting disagreement.** Can a classifier predict when human raters will split? Point-mass,
   soft-label, beta-binomial and probit heads on Measuring Hate Speech.
2. **LLM labels in place of human ones.** ModernBERT-large trained on human labels, on an LLM's labels,
   and on LLM labels after relabeling rounds, all scored against human labels on Latent Hatred.
3. **Robustness.** Recall and false-positive changes under misspelling, paraphrase and coded
   substitution ([report/red-team.md](report/red-team.md)). The LLM-drawn graph shrugs off every
   character attack, fixed or picked adaptively against the fine-tune, and paraphrase, with no
   normalizer; it reads coded group names (misses halve). Fine-tuned ModernBERT-large and the local graph
   predictor lose up to 37 and 21 points of recall to adaptive character attacks, which a rule
   normalizer takes back at no clean-text cost, but lose 16 to 41 points to coded names, which nothing
   local undoes. Every system depends on the group being named (+36 to +48 points when it is not).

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
