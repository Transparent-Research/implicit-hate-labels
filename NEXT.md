# After the planned experiments

Directions to try once experiments 1 to 3 are done. Not started.

## Routed review with data-quality-pipeline (preferred)

Use the loop from `data-quality-pipeline` (the `dqp` crate and CLI) on these labels:

1. Calibrate the classifier's loss and confidence against human labels, by stratum (answer x
   confidence, and focus group).
2. Rank cases by how much a review is worth: high calibrated loss, predicted rater disagreement
   (experiment 1's split probability), and disagreement between the classifier and its labels.
3. A frontier model (Opus 5.5) reviews the most valuable cases; a person reviews the special cases
   (refusals, the model and the classifier confidently opposed, and focus-group cases where the
   rater pool itself splits).
4. Report the result as dqp does: a seeded stratified draw with inclusion probabilities, and any
   reference that contains a model reported as agreement, never accuracy.

Experiment 1 bears on step 2. A comment's split is partly the comment and partly who rated it, so a
review queue should rank by the text-driven part (the severity-adjusted models in `exp1b_severity.py`).

## Latent Hatred through a mixture of reviewer types (Jesse, 2026-12-21)

Latent Hatred has no rater identities, only a majority label per post, but MHS gives us rater types: the mixture
fitted in experiment 3 (`ihl.judge_mixture`, PR #3) puts each MHS rater in a type with its own query over the graph,
P_t(yes | graph). The idea: treat each Latent Hatred label as a vote from an unknown mixture of those types, estimate
the type proportions pi_t of the Latent Hatred annotator pool from the training split (maximize the likelihood of the
majority labels under sum over t of pi_t P_t(yes | graph), with a Latent Hatred threshold since "implicit hate" is not MHS's
"hate speech"), then predict a test post's label as sum over t of pi_t P_t(yes | graph_i). Compare with the direct crowd query
fitted on Latent Hatred (report/graph-vs-text.md): if the mixture matches or beats it with far fewer free
parameters, the MHS types transfer across corpora and the Latent Hatred crowd's leanings are readable from its labels.

This is aleatoric in a different sense from experiment 1's heads: there the irreducible spread is over raters of a
comment; here it is over which type the unseen annotator was, a probability we can never resolve for a given label.
The two could meet: a beta-binomial or probit split head whose spread is explained by the type mixture. Needs the
routed MHS rounds first (types are identified by many raters per comment, and the type mixture rests on the 300
drawn raters today) and graphs on a Latent Hatred train split, which the routed Latent Hatred rounds supply.

## Curriculum learning by perplexity

Order or reject training samples by a language model's perplexity (or the classifier's own loss),
easy first or outliers dropped, and compare against training on everything. The risk on hate speech
is that rejection removes exactly the coded, unusual posts the task is about; report recall on
implicit hate by target group before and after.

## Paired estimator into dqp (after the red-team run)

`ihl.paired.paired_rates` is the one text-agnostic piece of experiments/red_team.py: two verdict sets on
the same items (original and variant), weights from a dqp draw, strata for the bootstrap, out come the miss
and flag rates before and after with the paired change and interval. Once the red-team report has fixed its
shape, it belongs in data-quality-pipeline as `dqp pair` beside `draw` and `calibrate`, with the design doc
gaining a robustness stage. The perturbers, the lexicon and the scoring stay in the producer repos.

## Predicted graph in place of the LLM's, redone (2026-12-23)

report/graph-vs-text.md withdrew its predicted-graph reading: the benchmark fed the predictor's confidences as
feature values. With every Latent Hatred post graphed there are no ungraphed test posts left, so the test is now
counterfactual: on each seed's graphed test split, swap the LLM graph for the predictor's (from a model whose
training excluded those posts, e.g. the refit holdout) and score graph-only and the stack both ways. That is the
question the routed loop rests on: how much of the graph's gain survives without the LLM.
