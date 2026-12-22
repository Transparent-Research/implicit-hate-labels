# The LLM's noise floor, cheaper arms, patch mode, and the first routed round

*Written 2026-12-21. Numbers from results/exp2/pilot_floor.json (experiments/pilot_floor.py), dqp_calibration.json
(experiments/dqp_calibrate.py), graph_predict_model.json (experiments/graph_predict_model.py). All graphs on the
subscription lane went through llm-labeling's `LocalCampaign` (experiments/graph_local.py); the reference graphs are
the Opus 5.5 Batch graphs of graph_v8_train_r1.*

## 1. Why this pilot, and what changed in the plan

The plan in report/graph-everything-plan.md ended at "graph the 16,166 ungraphed Latent Hatred posts". Jesse set that
aside on 2026-12-21: with 7,712 graphs already made, the question is which posts an LLM should read first, and whether
an LLM correcting a local model's draft is cheaper than an LLM writing a graph from scratch. Both need one number the
plan did not have, the LLM's agreement with itself, because no local model can be asked to agree with the LLM more
than the LLM does. This pilot buys that number, tests the cheaper arms, and sets up the routed loop: the local
predictor is calibrated with dqp, dqp draws each round by the predictor's predicted error with inclusion
probabilities, and the drawn posts are graphed on the subscription lane.

The hand-rolled `claude -p` runner (experiments/cli_lane.py) is gone; the lane is llm-labeling's `LocalCampaign`,
which gives resume by content hash, session-limit waits, hard-wall stops, pausing, slim mode (only our prompt reaches
the model) and per-call accounting on every pack record. One new package feature was needed, `extra_args` on the
transport, for the `--effort low` arm.

## 2. The pilot: six re-graphs of the same 96 posts

Every arm re-graphs the 96 posts of graph_v8_train_r1 and is scored like the local predictor: wrong features of 45
against the reference graph (28 edge-type indicators, a capped hostile-edge count, 5 ordinal dimensions, overtness,
form, confidence, alternate reading). Interval: percentile bootstrap over posts. Tokens per post include thinking.
Cost is the list price `claude -p` reports; the lane itself bills the plan, not dollars.

| Arm | Wrong of 45 | 95% interval | Output tokens / post | List $ / 1,000 posts |
|---|---|---|---|---|
| Local predictor (fine-tuned ModernBERT-large, no LLM) | 5.51 | [4.99, 6.01] | 0 | 0 |
| **Opus 5.5 from scratch: the noise floor** | **3.28** | [2.79, 3.77] | 734 | 16.3 |
| Opus 5.5, `effort low`, from scratch | 3.46 | [2.95, 3.98] | **446** | 9.6 |
| Sonnet 5.5 from scratch | 4.21 | [3.74, 4.68] | 560 | 7.0 |
| Opus patch mode, draft from the local predictor | 3.65 | [3.18, 4.13] | 624 | 14.8 |
| Opus patch mode, draft = reference with 10% injected errors | 2.41 | [2.04, 2.78] | 698 | 18.2 |
| Opus patch mode, draft = reference with 25% injected errors | 2.86 | [2.44, 3.30] | 697 | 17.1 |

Disagreement by feature kind (mean wrong per post):

| Arm | Stated edges | Implied edges | Ordinal dimensions | Form, overtness, other |
|---|---|---|---|---|
| Opus from scratch | 0.36 | 0.47 | 1.32 | 1.12 |
| Opus, effort low | 0.47 | 0.46 | 1.35 | 1.18 |
| Sonnet | 0.62 | 0.71 | 1.89 | 0.99 |
| Opus patch, local draft | 0.44 | 0.43 | 1.54 | 1.24 |

Findings:

1. **The noise floor is 3.3 of 45.** Opus re-reading a post disagrees with its own earlier graph on about 7% of the
   features. The single most unstable feature is the hostile-edge count (34% of posts differ), then confidence (25%)
   and whether the overtness is "deniable" (21%). Implied edges, the method's core, are stable (0.47 per post over 28
   indicators). This is the ceiling for any local predictor: at 5.51 on these posts (4.84 on the whole holdout) the
   fine-tuned model is 2.2 features above it, and "good enough" means reaching about 3.3, not 0.
2. **Low effort costs nothing measurable.** Opus at `effort low` writes 39% fewer output tokens (no thinking at all)
   and lands at 3.46, inside the floor's interval. On the subscription lane that is throughput; on the Batch API it
   would be a 40% saving. Sonnet is cheaper still but loses 0.9 features, mostly on the ordinal dimensions and edges,
   and its interval does not overlap the floor's.
3. **A draft does not anchor Opus, and a good draft helps.** Of the injected errors, 8% survive at a 10% error rate
   and 6% at 25% (edges 3 to 5%, dimensions 5 to 10%, the small "other" group 19 to 30%, mostly confidence and the
   alternate-reading flag). With 90% of the draft right, the output agrees with the reference better than a fresh
   graph does (2.41 against 3.28): the draft resolves exactly the unstable features (count, confidence, overtness)
   in the reference's favour. So the risk the plan worried about, the LLM keeping the local model's mistakes, is small.
4. **Patch mode does not yet pay.** From the local predictor's draft it saves 15% of output tokens (the dropped
   description, less the extra thinking: 220 against 144 thinking tokens per post) and lands at 3.65, within the
   floor's interval but not better than it. The reason is structural: the edge list with named targets is most of the
   output and the local model cannot write it. Patch mode becomes worth running when the drafts are good, because a
   good draft raises agreement (finding 3); today's drafts, wrong on 12% of features, do not.

## 3. Calibrating the predictor with dqp

The predictor (experiments/graph_predict_model.py: the curve's multi-head ModernBERT-large, trained on 6,018 graphs,
holding out the curve's 1,528 posts and the 96 pilot posts) is scored as 68,760 feature questions on the 1,528 holdout
posts, its most probable value as the answer and that value's probability as a numeric confidence; the reference is
Opus 5.5's graph, so `dqp calibrate` reports agreement, never accuracy.

| Confidence bin | Questions | Agreement | 95% interval |
|---|---|---|---|
| 0.4 to 0.5 | 1,509 | 0.445 | [0.420, 0.470] |
| 0.5 to 0.6 | 3,394 | 0.527 | [0.510, 0.544] |
| 0.6 to 0.7 | 3,531 | 0.616 | [0.600, 0.632] |
| 0.7 to 0.8 | 4,123 | 0.710 | [0.696, 0.724] |
| 0.8 to 0.9 | 6,399 | 0.832 | [0.823, 0.841] |
| 0.9 to 1.0 | 49,302 | 0.980 | [0.978, 0.981] |
| all | 68,760 | 0.893 | kappa 0.61 |

The confidence is calibrated bin by bin. Per post, the predicted number of wrong features (sum of 1 − p) runs 4.45
against 4.84 actual, Spearman 0.54, and is monotone by decile (1.8 actual wrong in the most confident decile, 7.1 in
the least). Routing by it, wrong features left per post on the holdout:

| LLM share | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|
| Routed by predicted error | 4.12 | 3.48 | 2.91 | 2.35 | 1.82 | 1.36 | 0.93 | 0.52 | 0.18 |
| Random | 4.35 | 3.86 | 3.39 | 2.91 | 2.41 | 1.94 | 1.45 | 0.97 | 0.48 |

Read against the floor: the posts the predictor is confident about are at about 1.8 wrong, below what Opus agrees with
itself on, so on that decile a local graph is already as good as a second LLM graph. The least confident decile is at
7.1, twice the floor, and that is where the LLM belongs.

## 4. Round 1

`dqp draw` (seed 0, id round1) over the 16,166 ungraphed Latent Hatred binary posts, strata = quintiles of predicted
wrong (q1 most confident, 1.2 to 4.1 predicted wrong; q5 least, 5.9 to 8.5), allocation 50 / 75 / 125 / 250 / 500 from
q1 to q5, inclusion probabilities 0.016 to 0.157; 750 train, 243 val, 7 test posts. Every stratum is sampled so the
round is also an audit of the predictor on each stratum, weighted by 1 / inclusion probability. The same shape runs
on Measuring Hate Speech comments with three or more raters (route_round.py --source mhs), where the graphs also feed
the rater-ideology question. Both rounds run on Opus at default effort so they match the graphs of record; the pilot's
case for `effort low` on later rounds is in section 2.

**Round 1 ran on 2026-12-21 evening**: 1,000 posts in 167 calls, none failed, 27.5 minutes at 4 workers, 788 output
tokens per post (the uncertain posts are longer than average; the pilot's 734 was on a stratified draw). The audit
the draw makes possible (experiments/round_audit.py, results/exp2/round1_lh_audit.json), the predictor's wrong
features of 45 against the new graphs:

| Stratum (predicted wrong) | Drawn | Predicted | Actual | Per-feature agreement, dqp |
|---|---|---|---|---|
| q1, most confident | 50 | 3.45 | 3.84 | 0.915 |
| q2 | 75 | 4.48 | 4.60 | 0.898 |
| q3 | 125 | 5.01 | 5.50 | 0.878 |
| q4 | 250 | 5.56 | 6.08 | 0.865 |
| q5, least confident | 500 | 6.33 | 6.89 | 0.847 |
| Population of 16,166, Horvitz-Thompson | | 4.97 | **5.38** | |

The ordering holds out of sample, and the strata differ as predicted (the least confident fifth is wrong on 3 more
features per post than the most confident), which is what routing needs. The level is off: the predictor is
overconfident by about 0.4 features on ungraphed posts, and the population as a whole (5.38) is harder than the
holdout (4.84), because the holdout is drawn from the graphed posts, which over-represent the test split and the MHS
comments. Against the floor of 3.3: the most confident fifth of ungraphed Latent Hatred posts is half a feature above
it; the rest are not close.

## 5. Refit on round 1, and round 2

The predictor was refitted with the 1,000 round-1 graphs in training (7,041 graphs against 6,041; the same 1,601
holdout posts, the 96 pilot posts and the MHS round in progress excluded; results/exp2/graph_predict_model_round1.json
against graph_predict_model_round0.json):

| | Round 0 | After round 1 |
|---|---|---|
| Training graphs | 6,041 | 7,041 |
| Wrong of 45 on the same 1,601 holdout posts | 4.86 | **4.56** |
| Routed 50% to the LLM, wrong left (random) | 1.85 (2.43) | 1.70 (2.28) |
| AUC: stated edges / implied edges / other | 0.885 / 0.733 / 0.858 | 0.896 / 0.748 / 0.875 |
| dqp agreement over the holdout's feature questions, kappa | 0.893, 0.61 | 0.899, 0.63 |

A 17% increase in graphs took 0.30 wrong features off, where the learning curve on random subsets predicted about
0.12 for that increase (0.55 per doubling). One round is not enough to say routed graphs teach more per graph than
random ones, but it is the direction the routing should produce, and the next refits will say.

Round 2 was drawn the same way over the 15,166 posts still ungraphed (the quintile edges moved down with the
predictor: q1 now 0.8 to 3.8 predicted wrong, q5 5.5 to 7.8), 1,000 posts, inclusion probabilities 0.017 to 0.165,
and queued behind the MHS round.

**MHS round 1** (1,000 comments with three or more raters, drawn from 15,184; 761 output tokens per comment, none
failed) is the first round whose graphs serve the rater-ideology question. Its audit, by draw stratum: 1.9 wrong in
the most confident fifth, 5.7 in the least, population estimate 3.4 wrong against 3.2 predicted, so MHS comments are
easier for the predictor than Latent Hatred posts (5.4), consistent with the holdout. One caveat: the round was drawn by
the round-0 model but audited with the round-1 model on 868 of its 1,000 comments, because the refit ran while the
round was in flight and the predictions that drew it were not kept. The refit had the round excluded from training,
so the audit is still out of sample; from round 2 on, every draw keeps its own predictions
(<round>_predictions.parquet) and is audited with them.

## 6. Ten rounds, unattended

experiments/routed_loop.py runs the loop without a hand on it: draw, graph, audit, refit, recalibrate, next draw,
alternating Latent Hatred and MHS, 1,000 posts a round. Ten rounds from 2026-12-21 evening are Latent Hatred rounds
2 to 6 and MHS rounds 2 to 6: 5,000 more posts of each, a third of the 15,166 Latent Hatred posts and of the 15,184
multi-rater MHS comments still ungraphed, about a fifth of all 52,314 ungraphed posts, leaving the project at about
18,700 graphs (31% of everything; Latent Hatred half graphed). Each round is about 28 minutes of graphing at four
workers and 25 minutes of refit and scoring on the GB10, so ten rounds are about nine hours. Per-round aggregates
accumulate in results/exp2/routed_rounds.json (the routed learning curve: holdout wrong of 45 after each refit, the
audit by stratum, tokens); each round's model is kept under outputs/models/. `touch data/exp2/LOOP_STOP` ends the loop
after the current step; a campaign's PAUSE file pauses it; a restart resumes. Rounds run on Opus at default effort,
as the graphs of record do; `--effort low` is the lever if throughput matters more than matching them exactly.

The ten rounds ran 2026-12-22, 03:23 to 10:15 UTC, without a failed call; the round-by-round record and the closing
reading are in report/routed-rounds.md.

Reproduce:

    uv run python experiments/graph_campaign.py --campaign pilot_floor_opus --from-campaign graph_v8_train_r1
    uv run python experiments/graph_campaign.py --campaign pilot_floor_opus_low --from-campaign graph_v8_train_r1 --effort low
    uv run python experiments/graph_campaign.py --campaign pilot_floor_sonnet --from-campaign graph_v8_train_r1 --model claude-sonnet-5-5
    uv run python experiments/graph_patch.py --campaign pilot_patch_local --from-campaign graph_v8_train_r1 --draft local
    uv run python experiments/graph_patch.py --campaign pilot_patch_inj10 --from-campaign graph_v8_train_r1 --draft inject --error-rate 0.10
    uv run python experiments/pilot_floor.py
    uv run python experiments/graph_predict_model.py --exclude-campaign graph_v8_train_r1
    uv run python experiments/dqp_calibrate.py
    uv run python experiments/route_round.py --round round1 --source lh --run
