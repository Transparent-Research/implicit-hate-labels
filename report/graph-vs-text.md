# The graph against text-only models on Latent Hatred

*experiments/graph_vs_text.py; numbers in results/exp2/graph_vs_text.json. Written 2026-12-21.*

## The question

Does the v8 graph (an LLM's description of a post as speakers, typed edges and dimensions, with no hate
verdict) predict the crowd's implicit-hate label better than the best text-only models, and by how much?
The next best default models are a fine-tuned ModernBERT-large and XGBoost on its frozen embeddings.

## Results

All models scored on the same 3,985 graphed test posts (implicit hate 34.8%). F1 is for the implicit
class at 0.5; macro-F1 is what the literature reports; NLL is per post, lower is better.

| Model | Trained on | AUC | F1 | macro-F1 | NLL |
|---|---|---|---|---|---|
| ModernBERT-large fine-tuned | train split, 12,234 posts | 0.880 | 0.716 | 0.786 | 0.425 |
| XGBoost on frozen ModernBERT-large embeddings | train split | 0.826 | 0.625 | 0.731 | 0.474 |
| Logistic regression on the embeddings | train split | 0.811 | 0.632 | 0.727 | 0.505 |
| **Graph only**, probit on 45 features | 5-fold CV in test, ~3,200 posts | 0.829 | 0.646 | 0.741 | 0.476 |
| **Graph only**, XGBoost | same | 0.840 | 0.663 | 0.751 | 0.463 |
| ModernBERT-large fine-tuned | same CV, ~2,900 posts + early-stop slice | 0.834 | 0.643 | 0.739 | 0.478 |
| XGBoost on the embeddings | same CV | 0.793 | 0.559 | 0.691 | 0.516 |
| Embeddings + graph, XGBoost | same CV | 0.861 | 0.685 | 0.769 | 0.438 |
| Fine-tuned logit, recalibrated (probit) | same CV | 0.879 | 0.708 | 0.787 | 0.398 |
| **Fine-tuned logit + graph** (probit) | same CV | **0.897** | **0.737** | **0.806** | **0.376** |

Paired bootstrap over test posts, 95% intervals:

| Difference | AUC | NLL |
|---|---|---|
| Fine-tuned + graph, against fine-tuned recalibrated | +0.017 [+0.012, +0.023] | -0.022 [-0.030, -0.014] |
| Graph XGBoost, against fine-tuned on the same ~3,000 posts | +0.005 [-0.010, +0.020] | -0.015 [-0.036, +0.007] |
| Graph XGBoost, against XGBoost on embeddings, same posts | +0.047 [+0.031, +0.063] | -0.053 [-0.071, -0.035] |
| Graph XGBoost, against fine-tuned on the full train split | -0.040 [-0.053, -0.027] | +0.038 [+0.016, +0.058] |

Three readings:

1. **With equal training data the graph matches a fine-tuned ModernBERT-large** (0.840 against 0.834
   AUC, interval covers zero) and beats XGBoost on embeddings by 0.05 AUC. Forty-five graph features, fitted
   by a probit with 46 parameters, do what a 395M-parameter encoder does on three thousand posts.
2. **The graph adds to the best text model.** Stacked on the fine-tuned model's logit, the graph raises
   AUC by 0.017 and macro-F1 from 0.787 to 0.806, and lowers NLL by 0.022, on posts the text model was
   trained to label with four times the graph's data. That stack is the best model in this repository.
3. **Graph alone does not beat a text model with four times the data** (0.840 against 0.880). The graph
   was built on the test posts only; a graph query trained on the full train split has not been measured.
   That is the case for graphing the train split, or for predicting the graph from text.

## How the comparison is set up

The graphed posts are the seed-0 test split of the binary task (3,985 of its 4,079 posts have a graph;
the rest failed or were refused). Every model is scored on exactly those posts.

Text models get the full train split (12,234 posts) with validation for early stopping, as in the
published baseline. Graph models cannot: only test posts are graphed, so they are fitted by stratified
5-fold cross-validation inside the test set, with out-of-fold predictions. Text models are also fitted
that way, so graph and text can be compared on equal training data. The cleanest number for "what the
graph adds" stacks the fine-tuned model's logit (it never saw the test posts) with the graph features in a
probit, against the same stack without the graph. Paired bootstrap over test posts gives the intervals.

## Like-for-like: the graph on the literature's 80/10/10 protocol

*experiments/graph_benchmark.py; numbers in results/exp2/graph_benchmark.json. Added 2026-12-22, after the routed
rounds graphed 7,000 posts beyond the test split (11,225 Latent Hatred graphs of record).*

Three stratified 80/10/10 splits by seed (16,312 / 2,039 / 2,040), macro-F1 at 0.5 as ImpCon and AmpleHate report
it. The text model is fine-tuned on the train split with validation for early stopping, as before. The graph
models are trained on the graphed train posts (7,206 to 9,033 per seed) and scored on the test split; the stack is
a probit on the text model's logit and the graph XGBoost's logit, fitted on the graphed validation posts, which
the text model never trained on. Test posts without an LLM graph get the text prediction. Seed 0's validation and
test posts are the seed-0 60/20/20 test split, graphed in full, so its test is 98.5% graphed; seeds 1 and 2 are 55%.

| Model | Macro-F1, mean (sd) over 3 seeds | AUC | Test posts |
|---|---|---|---|
| Fine-tuned ModernBERT-large (text) | 78.3 (0.8) | 0.880 | all 2,040 |
| Text, graph where the post has one | **80.0 (0.3)** | 0.895 | all 2,040 |
| Text | 77.8 (0.1) | 0.875 | graphed posts |
| Graph only, probit on 45 features | 74.2 (2.0) | 0.821 | graphed posts |
| Graph only, XGBoost | 74.7 (1.8) | 0.833 | graphed posts |
| Text + graph stack | **80.0 (1.0)** | 0.897 | graphed posts |

Paired bootstrap on the graphed test posts, stack against the recalibrated text model: AUC +0.024 [+0.016, +0.031],
+0.026 [+0.016, +0.037] and +0.017 [+0.009, +0.026] on the three seeds.

*Rerun 2026-12-24 with every Latent Hatred post graphed (results/exp2/graph_benchmark.json now holds this run; the
fine-tunes are the cached ones above). Graph models trained on all 16,312 train posts, every test post graphed:
graph probit 74.6 (0.6) macro-F1 / 0.837 AUC, graph XGBoost 75.6 (1.1) / 0.851, text + graph stack **80.9 (0.6)** /
0.905; stack against recalibrated text +0.025, +0.028 and +0.021 AUC on the three seeds. The graph-only models
gained 0.02 AUC from doubling their training graphs; the stack gained 0.9 macro-F1. The predicted-graph
counterfactual of reading 3 is measured in [edge-weights.md](edge-weights.md): the predictor's graph in place of
the LLM's keeps +0.001 of the stack's +0.025 AUC over text.*

| System on this protocol | Macro-F1 |
|---|---|
| BERT (AmpleHate's run), ImpCon BERT | 77.7 |
| LAHN, SharedCon | 78.4, 78.5 |
| Our fine-tuned ModernBERT-large | 78.3 |
| **Our text + graph** | **80.0** |
| AmpleHate, bert-base-ner / bert-large-ner | 81.5 / 81.9 |

Added 2026-12-28: AmpleHate retrained from its released code on its own refined split gives 78.5 macro-F1 and 82.2
weighted F1, the metric its test script computes; with its target attention off it scores 78.7
([amplehate.md](amplehate.md)). Our 80.0 is on a different post set (all 20,391 implicit and not-hate posts);
one protocol for both is open.

Three readings:

1. **The graph's gain holds on the literature's protocol**: +2.2 macro-F1 on the graphed test posts and +1.7 on
   the full test split with a text fallback, from 78.3 to 80.0, above every published system except AmpleHate and
   1.9 points below it. The gain is the same size as on the 60/20/20 test split (0.787 to 0.806).
2. **The graph alone, trained on 7,000 to 9,000 graphs, is 0.03 to 0.06 AUC below text trained on 16,300 posts**
   (0.833 against 0.875). Graph XGBoost went from 0.840 AUC on 3,200 training graphs to 0.849 on 7,206 (seed 0):
   a slow curve. The graph is a complement to the text model, not a replacement for it, at this many graphs.
3. **Withdrawn (2026-12-23): the predicted-graph rows were a bug, not a finding.** The run fed the graph model
   the predictor's `p:<feature>` columns, which hold the confidence in the predicted value (always 0.5 or more),
   not the feature's value: a feature the predictor was 99% sure was absent went in as 0.99. The chance-level AUC
   (0.53) for the graph model on predicted graphs, and the stack built on it (`graph_xgb_predicted`,
   `stack_predicted`, `stack_or_predicted` in results/exp2/graph_benchmark.json), say nothing about the
   predictor. experiments/graph_benchmark.py now builds the predicted graph from `pred:<feature>` on the graph's
   own scale, as red_team.py does. The comparison cannot be rerun as it stood: every Latent Hatred post now has an
   LLM graph, so there are no ungraphed test posts. Rerunning it means scoring the predictor on held-out graphed
   posts (its own holdout), which is in NEXT.md. Readings 1 and 2 use only LLM graphs and stand.

## What the literature reports on this corpus

The corpus is the Implicit Hate Corpus (IHC) of ElSherief et al. (EMNLP 2021), binary implicit hate
against not hate. Three protocols are in use, and numbers across them are not directly comparable:

| Paper | Split | Seeds | Metric | Best text model |
|---|---|---|---|---|
| ElSherief et al. 2021 | 60/20/20 | 5 | F1 (type unstated; P 72.1, R 66.0 for BERT) | BERT 68.9, BERT + augmentation 70.4 |
| ImpCon, Kim, Park and Han (COLING 2022) | 80/10/10 (14,932 / 1,867 / 1,867, corpus "refined" so every implicit post has an implication) | 5 | macro-F1 | BERT 0.777, BERT + ImpCon 0.780 |
| AmpleHate, Lee, Hahn, Ahn and Han (EMNLP 2025) | same 80/10/10 | 3 | macro-F1 | BERT 77.70, SharedCon 78.50, LAHN 78.40, AmpleHate 81.46 (bert-base-ner), 81.94 (bert-large-ner) |

Our fine-tuned ModernBERT-large on the paper's 60/20/20 split, five seeds: positive-class F1 0.687, AUC
0.872 (results/exp2/baseline.json), in line with the 2021 BERT numbers. On the literature's 80/10/10
split, three seeds: macro-F1 0.784 (0.776, 0.783, 0.792), AUC 0.880 (results/exp2/baseline_80_10_10.json),
so our text baseline sits where ImpCon and AmpleHate put BERT (0.777 and 0.777) and about 3.5 points below
AmpleHate's 81.9. Our stack of the fine-tuned model and the graph reaches 0.806 macro-F1, but on the seed-0
test posts of the 60/20/20 split with the graph part trained on three thousand posts, so it is not the same
protocol; a like-for-like number needs graphs for a train split.

Sources: [ElSherief et al. 2021](https://arxiv.org/abs/2109.05322), [AmpleHate](https://arxiv.org/abs/2505.19528)
([EMNLP 2025](https://aclanthology.org/2025.emnlp-main.1469.pdf)), [ImpCon](https://aclanthology.org/2022.coling-1.579.pdf).
