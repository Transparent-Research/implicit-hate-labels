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

## Curriculum learning by perplexity

Order or reject training samples by a language model's perplexity (or the classifier's own loss),
easy first or outliers dropped, and compare against training on everything. The risk on hate speech
is that rejection removes exactly the coded, unusual posts the task is about; report recall on
implicit hate by target group before and after.
