# Final assessment: the graph known, Opus asked directly, and the published scores

*experiments/final_assessment.py, 2026-12-24; numbers in results/exp2/final_assessment.json, Opus's direct labels
from experiments/opus_direct.py (results/exp2/opus_direct.json). Companion reports: report/graph-vs-text.md
(Latent Hatred models), report/mhs-graph-heads.md (MHS models), report/judge-inference.md and
report/lh-type-pool.md (rater types).*

## The question

Both corpora are graphed in entirety. Three comparisons close the modeling: our models with the graph known
against the best text models, against Opus 5.5 asked for the label directly, and against the published scores
on each corpus.

## Latent Hatred

The seed-0 test split of the binary task (4,079 posts, implicit hate 34.8%), every post graphed. "Opus asked
directly" is Opus 5.5 given the study's decisions on what counts as implicit hate (exp2_batch's v2 prompt) and
the same date line the graph prompt shows, returning a label (hate / not_hate / insufficient_context), a
confidence and a 0-100 probability; one pass on the subscription lane, 4,079 of 4,079 answered. "Opus predicting
the crowd" is a second pass on the same posts in which Opus is told how the corpus was annotated (three US crowd
workers on Mechanical Turk, their instructions, their habits) and asked for the probability that their majority
called the post implicit hate, not for its own view. The graph query is Opus's v8 graph of the post read by a probit over its 45 features, fitted on the crowd labels of the
train and validation splits. The text models and the stack are from report/graph-vs-text.md (the stack is fitted
by cross-validation inside the test split and exists for its 3,985 graphed posts). Scored against the crowd's
label on the 3,985 posts every system has; paired bootstrap over posts against Opus direct.

| System | AUC | macro-F1 | F1 | NLL | AUC vs Opus direct [95%] | macro-F1 vs Opus direct |
|---|---|---|---|---|---|---|
| Opus 5.5 asked directly, p_hate | 0.810 | 0.725 | 0.641 | 0.506 | | |
| Opus 5.5 asked directly, label | 0.724 | 0.726 | 0.639 | | | |
| **Opus 5.5 predicting the crowd**, p_crowd | 0.857 | 0.764 | 0.687 | 0.446 | +0.047 [+0.040, +0.053] | +0.039 [+0.029, +0.050] |
| Graph query, 13 compact features, probit | 0.831 | 0.740 | 0.646 | 0.476 | +0.021 [+0.009, +0.032] | +0.015 [+0.001, +0.030] |
| Graph query, 45 features, probit | 0.836 | 0.748 | 0.658 | 0.470 | +0.026 [+0.014, +0.037] | +0.023 [+0.009, +0.038] |
| Graph only, XGBoost (CV in test) | 0.840 | 0.751 | 0.663 | 0.463 | +0.029 [+0.018, +0.041] | +0.026 [+0.011, +0.041] |
| Fine-tuned ModernBERT-large, train split | 0.880 | 0.786 | 0.716 | 0.425 | +0.070 [+0.056, +0.084] | +0.061 [+0.045, +0.078] |
| Fine-tuned + graph stack (CV in test) | **0.897** | **0.806** | **0.737** | **0.376** | +0.087 [+0.074, +0.099] | +0.081 [+0.066, +0.097] |

Opus direct by its own confidence (against the crowd): low, 1,129 posts, AUC 0.66; medium, 1,500, 0.74; high,
1,356, 0.93 (macro-F1 0.88). It called 771 posts (19%) insufficient context; the crowd calls 24% of those
implicit hate, against 35% overall. Predicting the crowd, its confidence is as informative (low 0.64, medium 0.85,
high 0.93) and its mean probability, 0.347, matches the crowd's rate of 0.348 with no calibration. Against the
graph query on all 4,079 posts the crowd prediction is ahead by 0.021 AUC [0.010, 0.032].

Published scores on this corpus (report/graph-vs-text.md has the table and protocols; none is on this split):

| Paper, protocol | Metric | Best text model |
|---|---|---|
| ElSherief et al. 2021, 60/20/20 | F1 | BERT 68.9, BERT + augmentation 70.4 |
| ImpCon (COLING 2022), 80/10/10 | macro-F1 | BERT 77.7, + ImpCon 78.0 |
| AmpleHate (EMNLP 2025), 80/10/10 | macro-F1 | LAHN 78.4, SharedCon 78.5, AmpleHate 81.5 / 81.9 |
| This repository, 80/10/10, three seeds | macro-F1 | fine-tuned ModernBERT-large 78.3; text + graph **80.0** |
| This repository, 60/20/20 seed 0 | F1 / macro-F1 | fine-tuned 71.6 / 78.6; text + graph 73.7 / 80.6 |

What it shows:

1. **The question asked matters more than the graph.** Opus's own verdict under the study's written decisions
   reaches AUC 0.810 against the crowd; its graph read by a crowd-fitted query, 0.836; Opus asked what the crowd
   said, 0.857, ahead of the query by 0.021 [0.010, 0.032] and of its own verdict by 0.047. The first reading of
   this comparison, that a fitted query on the graph beats "Opus itself", was about the referee: the query had
   learned the crowd's weights and threshold from 16,000 labels, and the direct verdict had applied our rules.
   Told who the crowd is, Opus predicts them better than its own graph plus a probit does, with no labels at all,
   and lands on the crowd's base rate exactly. Opus is a different judge from the crowd, not a worse one.
2. **A fine-tuned text model still beats every zero-label system, and the stack beats everything**: 0.880 and
   0.897 AUC, 0.023 and 0.040 above the crowd prediction. For predicting this crowd's labels, 12,234 labeled
   posts are worth more than the LLM's judgment in any form, and the graph on top of the text model is the best
   model in the repository, above every published system but AmpleHate on the literature's protocol.
3. **What the graph is for is reuse, not accuracy over the model that drew it.** The same graph fed the crowd
   query, the rater types, the ordered probit, the severity head and the red-team arm, where the direct and the
   crowd predictions are each one number for one question. A calibrated probability matters too: the hard
   label, with insufficient_context counted as not hate, drops to 0.724.

## Measuring Hate Speech

Models from report/mhs-graph-heads.md (experiment 1's splits, five seeds, test comments with three or more
raters), the published model from Kennedy et al. 2020, and Opus asked directly on 2,000 comments drawn from the
seed-0 test comments with three or more raters (own answer to the survey item, the share of US crowd annotators
it expects to say yes, a 0-10 severity).

| Model | NLL per vote | split AUC | Severity MAE (all test) | Severity Pearson (all test) |
|---|---|---|---|---|
| Experiment 1, embeddings, best head (beta-binomial, one hidden layer) | 0.394 | 0.770 | | |
| Graph (45), boosted probit / Gaussian | 0.421 | 0.759 | 0.992 | 0.779 |
| Embeddings, boosted probit / Gaussian | 0.419 | 0.755 | 1.148 | 0.721 |
| Embeddings + graph, boosted probit / Gaussian | 0.396 | 0.793 | **0.942** | **0.814** |
| Embeddings + graph + rater severity, rating-level probit | **0.383** | **0.796** | | |
| Kennedy et al. 2020, RoBERTa-Large fine-tuned (protocol unstated) | | | 0.861 | 0.839 |

Opus asked directly on the 2,000 drawn comments (2,000 of 2,000 answered), against the crowd, beside the seed-0
boosted models refitted and scored on the same comments (paired bootstrap over comments, 95% intervals):

| Model | AUC of the yes share vs the majority | Pearson with the vote share | Spearman with the IRT score | Severity MAE |
|---|---|---|---|---|
| Opus direct: expected yes share / 0-10 severity | 0.858 | 0.655 | 0.833 (severity) | |
| Opus direct: own answer (yes vs majority) | macro-F1 0.713, accuracy 0.79 | | | |
| Graph (45), boosted probit / Gaussian | 0.859 (+0.001 [-0.014, +0.017]) | 0.656 (+0.001 [-0.023, +0.024]) | 0.830 (-0.003 [-0.014, +0.010]) | 0.899 |
| Embeddings, boosted probit / Gaussian | 0.885 (+0.027 [+0.005, +0.049]) | 0.688 (+0.033 [-0.004, +0.067]) | 0.745 (-0.088 [-0.110, -0.066]) | 1.099 |
| Embeddings + graph, boosted probit / Gaussian | **0.908** (+0.050 [+0.033, +0.068]) | **0.743** (+0.089 [+0.060, +0.116]) | **0.856** (+0.023 [+0.010, +0.035]) | **0.866** |

What it shows:

1. **On MHS the graph query ties Opus's direct estimate of the crowd**, on the votes (AUC 0.859 against 0.858,
   Pearson 0.656 against 0.655) and on the severity order (Spearman 0.830 against 0.833), every interval covering
   zero. Asked how many annotators would say yes, Opus is as good as its own graph read by a fitted query; on
   Latent Hatred, where the question was its own verdict under written decisions, the query beat it by 0.026 AUC.
2. **Text plus graph beats Opus direct on every measure**: +0.050 AUC on the majority, +0.089 Pearson on the
   vote share, +0.023 Spearman on severity. Frozen embeddings alone beat it on the votes but trail badly on
   severity (-0.088): the severity scale is in the graph, not in the frozen text embedding.
3. **Opus's severity guess is good and its own answer is not the crowd's.** Its 0-10 severity orders comments
   with the IRT score at Spearman 0.83, as well as the graph model; its own yes/unclear/no answer agrees with the
   crowd's majority at 79%, with "unclear" on 21% of comments.

Cost of the direct labels on the subscription lane, notional API prices: Latent Hatred 4,079 posts at 220 output
tokens a post, about $5.6 per 1,000 posts, 2.3 hours at four workers; the crowd prediction on the same posts 154
tokens, $4.3 per 1,000, 1.7 hours; MHS 2,000 comments at 134 tokens, $4.0 per 1,000, 43 minutes. A v8 graph costs about ten times as much per post (report/pilot-floor.md) and is reusable for
every query, type model and severity head above.

## Caveats

- Opus drew every graph and also answered directly and predicted the crowd; the comparison is between three
  ways of using one model's reading, with the crowd as the referee. Not tested: the crowd prediction stacked on
  the fine-tuned text model, which would say whether it carries anything the text model and the graph do not.
- The Latent Hatred stack is fitted by cross-validation inside the test split (report/graph-vs-text.md); its
  like-for-like number on the 80/10/10 protocol is 80.0 macro-F1.
- The published MHS numbers are single runs with the protocol unstated.
