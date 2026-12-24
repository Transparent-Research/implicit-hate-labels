# Labeling everything: stages and progress

*Started 2026-12-22. The tables between the markers are rendered by experiments/labeling_progress.py after every step
of experiments/label_stages.py; the prose is written by hand. The routed rounds before this campaign, and what they
showed about the predictor, are in report/routed-rounds.md.*

## The decision

Jesse, 2026-12-22: finish Latent Hatred in its entirety, then 15,000 MHS comments. The local graph predictor may
never be good enough to stand in for the LLM's graph; if so, the project needs every post graphed by a frontier
model, and the modeling (per-rater predictions, then aleatoric modeling of Latent Hatred) proceeds from there.
The routed loop stays as the way of labeling, because each round is also a measurement the data-quality pipeline
needs: the predictor against the population, by stratum, with inclusion probabilities.

## Round size

Rounds of 2,000 posts, allocation q5 1,000 / q4 500 / q3 250 / q2 150 / q1 100 (the earlier 1,000-post rounds
doubled), the last round of a stage taking whatever is left. The reasons:

- The audit is the point of a round when everything will be graphed anyway, and its precision is set by the
  smallest stratum: 50 posts in q1 gave per-stratum agreement intervals about 0.03 wide; 100 halves the variance.
  Larger rounds than 2,000 would leave the Latent Hatred stage with fewer than five audits, too few for a curve.
- The refit is the overhead: 16 to 20 minutes at 20,000 graphs, growing with the graphs. At 2,000 posts a round
  (about 55 minutes of graphing) a refit every round costs a quarter of the time on Latent Hatred; on MHS, where
  the predictor is already near the noise floor on the confident strata, the refit runs every second round.
- A round is the unit of failure and of resumption: the campaign resumes by file, the draw is kept, and a round
  that stops is picked up at its first unfinished step.

Expected: Latent Hatred 9,166 posts in five rounds (about six hours with refits), the 1,089 explicit-hate posts
as one plain campaign (half an hour), then MHS 7,184 three-plus-rater comments in four rounds and 7,816 two-rater
comments in four rounds (about eight hours with refits every second round). About fifteen hours in all.

## Stages

1. **lh_rest**: every ungraphed post of the Latent Hatred binary task, routed, refit every round.
2. **lh_explicit**: the explicit_hate posts, outside the binary task and outside the predictor's pool, one campaign.
3. **mhs_3plus**: every ungraphed MHS comment with three or more raters, routed, refit every second round.
4. **mhs_2**: two-rater comments, least confident first, up to the 15,000 MHS total.
5. **mhs_2_rest** (added 2026-12-23, Jesse: another stack of 15,000 MHS after the plan, which is the rest of the
   corpus): the 3,452 two-rater comments left after stage 4.
6. **mhs_1**: the 9,696 one-rater comments, which completes MHS: every one of its 39,565 comments graphed.
   Stages 5 and 6 are about seven rounds and seven hours, refit every second round, chained to start when stage 4 ends.


## Checkpoints

**2026-12-23 03:17 UTC, stage 1 complete: every post of the Latent Hatred binary task has a graph (20,391 of
20,391).** Five rounds in six hours, 9,166 posts, no failed call, 720 to 775 output tokens a post. The audits, pool
when drawn / predicted / actual wrong of 45: 9,166 / 3.68 / 4.16; 7,166 / 3.30 / 3.84; 5,166 / 2.91 / 3.59; 3,166 /
2.70 / 2.93; 1,533 / 2.24 / 2.37 (the last a census, not a sample). Three things the stage showed:

- The residue was easy, as the predictor said: the last 3,166 posts came in under the LLM's own noise floor of 3.3,
  and the final 1,533 at 2.4. On those posts the local graph was already as good as a second LLM graph, so graphing
  them completed the corpus rather than corrected the predictor. The gap between predicted and actual shrank with
  the pool (+0.48, +0.54, +0.68, +0.23, +0.13 in features; 13%, 16%, 23%, 9%, 6%).
- The refits went 4.16, 4.02, 4.03, 3.97 and then 4.23 on the fixed holdout. The last step, after the 1,533 easiest
  posts joined the training set, is the largest single move of the campaign and reproduces exactly on a rerun, so
  it is the model, not chance: a plausible reading is that the easy residue shifted the feature balance of the
  training set. The MHS refits will show whether it persists. The predictor's MHS predictions also moved: the
  28,148-comment pool reads 3.65 raw under this model against 2.99 under the previous one.
- Exhausting a pool broke two scripts that assumed one: the scorer (nothing to score; the first driver run died on
  it, and the chained second run died the same way before the fix) and the audit calibration (no quintiles of an
  empty pool). Both now treat an empty pool as a state, which dqp's own pipeline should too: a population can be
  fully labeled, and the record of that is part of the campaign's record.

Stage 2, the 1,089 explicit-hate posts, started 03:17 UTC.


**2026-12-23 07:51 UTC, stage 3 complete: every MHS comment with three or more raters has a graph.** Five rounds
(8 to 12) in four hours, 8,184 comments, no failed call. Pool when drawn / predicted / actual wrong of 45:
8,184 / 2.55 / 2.93; 7,184 / 3.15 / 3.13; 5,184 / 2.02 / 2.39; 3,184 / 1.51 / 1.85; 1,547 / 0.99 / 1.39 (a census).
MHS stands at 19,601 of 39,565 graphed. Three things the stage showed:

- The same shape as Latent Hatred, with a lower floor: the pool drained from 2.9 to 1.4 wrong features as the
  rounds took the uncertain fifth first, and the gap held at +0.3 to +0.4 in features in every round but one. The
  exception, round 9 (+0.09 on a predicted 3.15), was drawn by the model refit after Latent Hatred's final round,
  whose level on the MHS pool had jumped from 2.99 to 3.65 while its holdout error rose. The next refit brought
  the level back down (2.79 raw) and the gap back (+0.48). A gap that closes because the predictor's confidence
  moved, not because its predictions improved, is the case for calibrating from the draws and not from the
  predictor's own level.
- The refits went 3.95 (best so far), 3.92 (new best) and then 4.02 on the fixed holdout. The last step followed
  the census of the 1,547 easiest comments, exactly as 3.97 to 4.23 followed Latent Hatred's census of its 1,533
  easiest posts. Two stages, the same move: adding a pool's easiest residue to the training set makes the predictor
  worse on the holdout. The likely mechanism is that the residue is nearly all-absent features (hostile edges,
  dehumanization, incitement near zero), which shifts the heads toward predicting absence; the refit after the
  next ordinary round has undone it both times, so it is not a problem for routing, but it says the training set's
  composition matters more than its size at this scale, and that a final census round should perhaps not be
  trained on at all, or should be down-weighted.
- The lagged calibration's leave-one-round-out RMSE on MHS is 0.28 (linear) against 0.49 uncorrected, over
  twelve rounds, a stable half. The corrected level of the 20,964-comment pool going into the two-rater stage is
  3.63 against 3.22 raw.

Stage 4, two-rater comments to the 15,000 total, started 07:51 UTC: round 13 drew 2,000 of the 11,268.


**2026-12-23 12:23 UTC, stage 4 complete and with it the first stack: Latent Hatred in entirety and 15,000 MHS
comments, 25,000 graphs in 15 hours.** The two-rater stage took four rounds (13 to 16), 7,816 comments, no failed
call. Pool when drawn / predicted / actual wrong of 45: 11,268 / 3.25 / 3.59; 9,268 / 3.03 / 3.32; 7,268 / 2.71 /
3.04; 5,268 / 2.39 / 2.66. The gap sat at +0.27 to +0.34 in every round. MHS stands at 26,417 of 39,565 graphed;
13,148 remain, the second stack. Two things the stage showed:

- A fresh pool is harder than the last pool's residue, and the routed order then drains it at the same rate: the
  two-rater comments opened at 3.6 wrong features (the three-plus residue had closed at 1.4) and fell 0.3 a
  round. Across four stages and 17 routed rounds the predictor's ranking has not once been wrong about which
  fifth of a pool is hardest, and its level has been low in every round but one, by a quarter to a third of a
  feature.
- The refits went 3.94 and 3.86 on the fixed holdout, the campaign's best, from 45,207 training graphs. This
  stage's last round was a routed draw and not a census, and the holdout improved; the two census rounds (Latent
  Hatred's 1,533, the three-plus-rater 1,547) remain the only refits that went backwards. By domain the holdout
  reads 4.23 on Latent Hatred posts and 3.39 on MHS comments, against the LLM's own repeat disagreement of 3.3 on
  Latent Hatred: on MHS the predictor is close to the noise floor of its target; on Latent Hatred it is not.

Stage 5, the 3,452 two-rater comments left, started 12:23 UTC.


**2026-12-23 14:10 UTC, stage 5 complete: every MHS comment with two or more raters has a graph (29,869 of
39,565).** Two rounds, 3,452 comments, no failed call: 3,452 / 1.87 / 2.20 and the census 1,761 / 1.27 / 1.56
(pool / predicted / actual). The census refit moved the holdout from 3.86 to 3.93: the third stage-closing census,
the third regression, with no exception, so the finding stands as a rule for dqp: a census of a pool's easiest
residue is a labeling step, not a training step, and should be excluded or down-weighted when the predictor is
refit. Stage 6, the 9,696 one-rater comments, started 14:10 UTC; five rounds, about four hours.


**2026-12-23 20:06 UTC, stage 6 complete and with it the campaign: every Latent Hatred post (20,391 binary-task
plus 1,089 explicit) and every one of MHS's 39,565 comments has a graph.** Five rounds (19 to 23) in six hours,
9,696 comments, no failed call. Pool when drawn / predicted / actual wrong of 45: 9,696 / 3.00 / 3.30; 7,696 / 2.75
/ 3.03; 5,696 / 2.41 / 2.62; 3,696 / 1.94 / 2.09; 1,957 / 1.48 / 1.47 (the census). The header's 39,635 counts
graph files across campaigns; the 70 beyond 39,565 are the mhs_v8_linking re-graphs of comments that already had
one. Three things the stage showed:

- The one-rater comments behaved like the two-rater ones: opened at 3.3 wrong features, drained 0.3 to 0.5 a
  round, and the predictor's level stayed low by 0.2 to 0.3 until the census, where for the first time in 23
  rounds predicted and actual met (1.48 against 1.47). The census is the pool's easiest residue, where the
  predictor's confidences are best calibrated.
- The refits went 3.88, 3.82 and then 3.82 again after the census (3.823 to 3.822), from 58,355 training graphs.
  The fourth stage-closing census is the first that did not make the holdout worse, so the rule above weakens
  from three of three to three of four. By domain the census still moved the holdout the same way: MHS 3.28 to
  3.24, Latent Hatred 4.25 to 4.28. A census of MHS comments helps on MHS and costs a little on Latent Hatred,
  which fits the reading that the residue shifts the feature balance toward absence; the recommendation to
  exclude or down-weight census rounds in a refit stands, now as a measured trade rather than a rule.
- The audit calibration over all 23 MHS rounds picks the linear map (leave-one-round-out RMSE 0.205, ratio 0.208,
  none 0.428): the predictor's level, corrected by one line fitted on the audits, is good to about a fifth of a
  feature per round. With both pools empty there is nothing left to price; the maps are kept for the next corpus.

What the campaign leaves: 61,115 graph files, a dqp draw and audit for each of 35 rounds (12 Latent Hatred, 23
MHS, counting the routed rounds before this campaign), and the predictor at 3.82 wrong of 45 on its fixed holdout (Latent
Hatred 4.28, MHS 3.24, against the LLM's own repeat disagreement of 3.3 on Latent Hatred). The modeling the
decision was for (per-rater predictions, then the aleatoric modeling of Latent Hatred) can start.


**2026-12-23 20:06 UTC, all stages done: both corpora are graphed in entirety.** Latent Hatred 21,480 of 21,480
posts, Measuring Hate Speech 39,565 of 39,565 comments. This campaign graphed 39,403 of them in 23 hours (21:10 UTC
on 2026-12-22 to 20:06 UTC on 2026-12-23) in 22 routed rounds and one plain campaign, with no failed call and no
post refused; the subscription lane held about 1,600 graphs an hour at 4 workers, and the refits took the other
third of the clock. The one-rater stage ran 9,696 / 3.00 / 3.30; 7,696 / 2.75 / 3.03; 5,696 / 2.41 / 2.62;
3,696 / 1.94 / 2.09; and the census 1,957 / 1.48 / 1.47 (pool / predicted / actual). What the whole run says:

- **The predictor's ranking was right in all 22 rounds and its level low in 21.** Across six stages and four
  fresh pools the first-drawn fifth was always the hardest and the residue always the easiest; every pool
  drained at about 0.3 wrong features a round. The level gap was +0.1 to +0.7 features, +0.3 typical, shrinking
  with the pool, and zero on the final census (1.48 against 1.47). The lagged calibration on the draws halves it
  (leave-one-round-out RMSE on MHS 0.21 against 0.46 uncorrected over 23 rounds), which is the dqp design agreed
  on 2026-12-23: weights into `calibrate`, the map into the next `draw`.
- **The predictor ended at 3.82 wrong of 45 on the fixed holdout, from 4.86 at the start of the routed rounds,
  trained on 52,600 graphs.** By domain 4.28 on Latent Hatred and 3.24 on MHS; the LLM's own repeat disagreement
  on Latent Hatred is 3.3. So on MHS the local model now predicts the LLM's graph about as well as the LLM repeats
  it, and on Latent Hatred it is a full feature short. The learning curve is slow (4.16 to 3.82 over 30,000
  added graphs); Jesse's reading stands: the graph itself is the asset, the predictor is a router.
- **Census rounds hurt the refit three times out of four** (Latent Hatred 3.97 to 4.23, three-plus 3.92 to 4.02,
  two-rater 3.86 to 3.93; the one-rater census held at 3.82). A pool's easiest residue is nearly all-absent
  features and shifts the heads toward absence; the next ordinary refit undid it each time. For dqp: a census is
  a labeling step, not a training step.
- **Two scripts assumed a pool never empties** and died when one did (the scorer, the audit calibration). Both
  now treat an exhausted pool as a state. A labeling pipeline reaches the end of its population; dqp's record of
  a campaign should include that.

What exists now: a v8 graph for every post of both corpora, under data/exp2/graph_v8_* and data/mhs/mhs_v8_*,
with each round's population, draw, predictions and audit beside it; a predictor and its predictions for the
holdout; and this record. Next, per the plan of 2026-12-22: per-individual predictions from the graphs on MHS,
and aleatoric modeling of latent hate.

<!-- progress:begin -->

*Rendered 2026-12-24 01:23 UTC by experiments/labeling_progress.py. Graphs of record: Latent Hatred 21,480 (binary task 20,391 posts, plus 1,089 explicit), MHS 39,565 of 39,565 comments.*

### Stages

| Stage | Population | Round size | Refit every | Rounds done | Graphed in stage | State |
|---|---|---|---|---|---|---|
| lh_rest | every ungraphed post of the Latent Hatred binary task (9,166 at the start) | 2000 | 1 | 5 | 9,166 | complete |
| lh_explicit | the 1,089 explicit_hate posts the binary task leaves out, so the corpus is graphed in entirety | one campaign |  | 1 | 1,089 | complete |
| mhs_3plus | every ungraphed MHS comment with three or more raters (7,184 at the start) | 2000 | 2 | 5 | 8,184 | complete |
| mhs_2 | two-rater comments up to the 15,000 MHS total, least confident first | 2000 | 2 | 4 | 7,816 | complete |
| mhs_2_rest | the two-rater comments left after mhs_2 (3,452 at the start) | 2000 | 2 | 2 | 3,452 | complete |
| mhs_1 | every one-rater comment (9,696 at the start), which completes MHS | 2000 | 2 | 5 | 9,696 | complete |

### Rounds

| Stage | Round | Pool when drawn | Allocation | Drawn | Graphed | Output tokens / post | Audit: predicted / actual over the pool | Refit: holdout wrong of 45 | Minutes | State |
|---|---|---|---|---|---|---|---|---|---|---|
| lh_rest | round8 | 9,166 | q5=1000,q4=500,q3=250,q2=150,q1=100 | 2000 | 2000 | 775 | 3.68 / 4.16 | 4.16 | 75.1 | done |
| lh_rest | round9 | 7,166 | q5=1000,q4=500,q3=250,q2=150,q1=100 | 2000 | 2000 | 758 | 3.30 / 3.84 | 4.02 | 73.9 | done |
| lh_rest | round10 | 5,166 | q5=1000,q4=500,q3=250,q2=150,q1=100 | 2000 | 2000 | 728 | 2.91 / 3.59 | 4.03 | 74.3 | done |
| lh_rest | round11 | 3,166 | q5=1000,q4=500,q3=250,q2=150,q1=100 | 1633 | 1633 | 669 | 2.70 / 2.93 | 3.97 | 62.9 | done |
| lh_rest | round12 | 1,533 | all | 1533 | 1533 | 587 | 2.24 / 2.37 | 4.23 | 25.0 | done |
| lh_explicit | all | 1,089 |  |  | 1089 | 813 |  |  | 30.1 | done |
| mhs_3plus | round8 | 8,184 | q5=500,q4=250,q3=125,q2=75,q1=50 | 1000 | 1000 | 683 | 2.55 / 2.93 |  | 0.1 | done |
| mhs_3plus | round9 | 7,184 | q5=1000,q4=500,q3=250,q2=150,q1=100 | 2000 | 2000 | 700 | 3.15 / 3.13 | 3.95 | 78.0 | done |
| mhs_3plus | round10 | 5,184 | q5=1000,q4=500,q3=250,q2=150,q1=100 | 2000 | 2000 | 687 | 2.02 / 2.39 |  | 48.0 | done |
| mhs_3plus | round11 | 3,184 | q5=1000,q4=500,q3=250,q2=150,q1=100 | 1637 | 1637 | 575 | 1.51 / 1.85 | 3.92 | 62.4 | done |
| mhs_3plus | round12 | 1,547 | all | 1547 | 1547 | 483 | 0.99 / 1.39 | 4.02 | 55.9 | done |
| mhs_2 | round13 | 11,268 | q5=1000,q4=500,q3=250,q2=150,q1=100 | 2000 | 2000 | 797 | 3.25 / 3.59 |  | 55.3 | done |
| mhs_2 | round14 | 9,268 | q5=1000,q4=500,q3=250,q2=150,q1=100 | 2000 | 2000 | 766 | 3.03 / 3.32 | 3.94 | 86.6 | done |
| mhs_2 | round15 | 7,268 | q5=1000,q4=500,q3=250,q2=150,q1=100 | 2000 | 2000 | 723 | 2.71 / 3.04 |  | 50.4 | done |
| mhs_2 | round16 | 5,268 | q5=908,q4=454,q3=227,q2=136,q1=91 | 1816 | 1816 | 676 | 2.39 / 2.66 | 3.86 | 79.6 | done |
| mhs_2_rest | round17 | 3,452 | q5=1000,q4=500,q3=250,q2=150,q1=100 | 1691 | 1691 | 631 | 1.87 / 2.20 |  | 36.7 | done |
| mhs_2_rest | round18 | 1,761 | all | 1761 | 1761 | 521 | 1.27 / 1.56 | 3.93 | 70.0 | done |
| mhs_1 | round19 | 9,696 | q5=1000,q4=500,q3=250,q2=150,q1=100 | 2000 | 2000 | 734 | 3.00 / 3.30 |  | 51.8 | done |
| mhs_1 | round20 | 7,696 | q5=1000,q4=500,q3=250,q2=150,q1=100 | 2000 | 2000 | 719 | 2.75 / 3.03 | 3.88 | 93.2 | done |
| mhs_1 | round21 | 5,696 | q5=1000,q4=500,q3=250,q2=150,q1=100 | 2000 | 2000 | 669 | 2.41 / 2.62 |  | 46.3 | done |
| mhs_1 | round22 | 3,696 | q5=1000,q4=500,q3=250,q2=150,q1=100 | 1739 | 1739 | 618 | 1.94 / 2.09 | 3.82 | 81.7 | done |
| mhs_1 | round23 | 1,957 | all | 1957 | 1957 | 490 | 1.48 / 1.47 | 3.82 | 83.0 | done |

What each round leaves behind, for dqp: `<round>_population.jsonl` (every candidate with its stratum, raw and audit-corrected predicted cost), `<round>_draw.json` (dqp-draw/1: the sample with inclusion probabilities), `<round>_predictions.parquet` (the predictions that drew it), the campaign's per-call records (what the model was shown, tokens, cost), `results/exp2/<round>_<source>_audit.json` (the predictor against the LLM's graphs by stratum and over the pool, with dqp's per-stratum agreement), and after a refit `graph_predict_model_<source>_<round>.json`, `dqp_calibration.json` and `audit_calibration.json`.

<!-- progress:end -->
