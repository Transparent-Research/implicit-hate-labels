# Graphing everything: cost, what a local model can take over, and whether drafts save LLM work

*Written 2026-12-21. Numbers from the campaign state files under data/ (usage), results/exp2/graph_predict.json,
graph_predict_curve.json and post_perplexity.json (experiments/graph_predict.py, graph_predict_curve.py,
post_perplexity.py), and the Claude API price list (Opus 5.5 $4 / $20 per million input / output tokens, cache
reads $0.20; Batch API half price; Sonnet 5.5 $2 / $10; Haiku 5.5 $0.10 / $0.50).*

## 1. What is graphed and what is not

| Corpus | Posts | Graphed (v8) | Not graphed |
|---|---|---|---|
| Latent Hatred, binary task (implicit + not hate) | 20,391 | 4,225 (seed-0 test split 3,985; train review draws 192; validation check 48) | 16,166 |
| Latent Hatred, explicit hate (not in the binary task) | 1,089 | 0 | 1,089 |
| Measuring Hate Speech comments | 39,565 | 3,487 (300 drawn raters' comments 3,417; 70 linking) | 36,148 (82,979 ratings) |

So 7,712 of 61,045 posts (13%) have graphs; the Latent Hatred binary task alone is 33% of all posts.
No graph model has been trained on a train split, so the graph has only been tested with a quarter of the
text models' training data (report/graph-vs-text.md).

## 2. What a graph costs

Measured on graph_v8_test (4,079 posts, Opus 5.5, Batch API, six posts per request, default effort, which
is `medium` with thinking on): 733 output tokens per post including thinking, 57 uncached input tokens plus
676 cached (the system prompt), $30.94 in all, which the price list reproduces to within 1%. **Output
tokens are 97% of the cost.**

| Lane | $ per 1,000 posts | Latent Hatred, 17,255 posts | MHS, 36,148 comments | Everything, 53,403 |
|---|---|---|---|---|
| Opus 5.5, Batch (what the test split used) | 7.6 | $131 | $274 | **$405** |
| Opus 5.5, Batch, `effort: low` (estimate; thinking is part of the 733 tokens) | ~6 | ~$100 | ~$215 | ~$320 |
| Sonnet 5.5, Batch (untested on this prompt) | 3.8 | $66 | $137 | $203 |
| Haiku 5.5, Batch (untested; unlikely to read coded speech) | 0.2 | $3 | $7 | $10 |
| Subscription lane (`claude -p`, Opus; what the MHS graphs used) | 0 marginal | 4.4 h | 9.3 h | 13.7 h wall-clock |

The subscription lane ran 3,417 MHS comments in 53 minutes at 4 workers (3,900 posts per hour) with no
failed calls recorded; whether it holds that rate for 14 hours against plan limits is untested.

**Duplicates do not shrink the bill.** Of the 16,166 ungraphed Latent Hatred posts, 25 are exact duplicates
of another post after normalizing case, URLs and handles; 1,028 (6%) have a near duplicate at cosine 0.8 or
above on character n-grams, and 364 (2.3%) are near duplicates of a post that already has a graph. At most
a few percent could inherit a graph.

## 3. How many graphs does a local predictor need? A curve, not a number

The earlier draft said "a predictor fine-tuned on 20,000 graphs". That number came from nowhere but the
train split's size. The measured answer (experiments/graph_predict_curve.py: a fixed 1,528-post holdout,
training on nested subsets of the other 6,114 graphed posts, Latent Hatred and MHS pooled):

| Training graphs | Frozen embeddings + logistic: wrong of 45 | Fine-tuned ModernBERT-large, one head per feature: wrong of 45 | Fine-tuned implied-edge AUC | Fine-tuned stated-edge AUC | Routed 50% to LLM, wrong left (fine-tuned) | Random 50% |
|---|---|---|---|---|---|---|
| 500 | 6.46 | | | | | |
| 1,000 | 6.58 | 5.94 | 0.52 | 0.74 | 2.51 | 2.97 |
| 2,000 | 6.94 | 5.28 | 0.59 | 0.83 | 2.10 | 2.64 |
| 4,000 | 6.83 | 4.91 | 0.72 | 0.87 | 1.88 | 2.46 |
| 6,114 | 6.46 | **4.52** | **0.76** | **0.89** | **1.67** | 2.26 |

Three answers to the three questions:

- **Is fine-tuning needed?** Yes. The frozen model's curve is flat from 500 to 6,000 graphs: it is
  capacity-limited, and 20,000 graphs would do nothing for it. The fine-tuned model loses about 0.55 wrong
  features per post per doubling of training graphs, and its implied-edge AUC rises about 0.07 per doubling
  (from 0.52 at 1,000 to 0.76 at 6,000, flattening). Read off the line: ~4.0 wrong at 12,000 graphs, ~3.5
  at 24,000, ~3.0 at 50,000; implied-edge AUC around 0.80 at 12,000 and 0.84 at 24,000.
- **As a share of the data:** the 7,712 graphs we have are 13% of all posts; the Latent Hatred binary task
  (20,391) is 33%; everything is 61,045. There is no threshold at which the predictor "can be routed"; what
  the curve gives is the error left at each LLM budget, and that is what dqp prices. At 6,114 graphs the
  fine-tuned model's uncertainty ranking beats random routing by 26% at a 50% budget (1.67 against 2.26
  wrong features per post), against 15% for the frozen model.
- **Is it a function of target complexity?** Yes, more than of count. Frozen implied-edge AUC stays near
  0.6 whatever the number of positives. Fine-tuned, a rare but lexical feature is easy (criminal-category
  edges implied without deniability: 20 positives, AUC 0.99) and the method's core feature is the hardest
  with the most data (protected-group edges implied with high deniability: 228 positives, AUC 0.63;
  implied with plausible deniability: 1,424 positives, AUC 0.76). Stated edges and form reach 0.87 to 0.94.
  Deniable implication is what the LLM is for, and it is what the local model learns last.

What the curve cannot say yet is where "good enough" is, because the LLM's own repeatability is unmeasured:
two Opus graphs of the same post will not agree on all 45 features either. The noise floor (from-scratch
graphs of ~96 already-graphed posts) is the first thing the pilot should buy; the predictor is "done" when
its error reaches that floor, and dqp's `accept` cost for a post is (1 - p) x C relative to it.

## 4. Perplexity and uniqueness do not say which posts can skip the LLM

Label-free scores on all 23,808 Latent Hatred and graphed MHS posts (experiments/post_perplexity.py):
perplexity under gemma-3-1b-it, the share of a post's word trigrams unique in the corpus, nearest-neighbour
cosine on character n-grams, and length. Against the local predictor's per-post errors (Spearman):
perplexity +0.12, uniqueness 0.00, near-duplicate similarity +0.04, length -0.07; against the local model's
own predicted error, +0.41. Low-perplexity posts have slightly fewer errors (5.6 in the lowest quintile
against 6.5 to 6.8 above), but they are also the longest posts (35 words against 10), and graph size, the cost
proxy, follows length (rho +0.27), not perplexity (-0.02).

Routing by any label-free score is random routing:

| LLM share | 10% | 20% | 30% | 50% | 70% |
|---|---|---|---|---|---|
| Local model's predicted error | 5.62 | 4.85 | 4.13 | 2.76 | 1.50 |
| Perplexity, high first | 5.79 | 5.10 | 4.42 | 3.08 | 1.77 |
| Perplexity, low first | 5.93 | 5.32 | 4.68 | 3.37 | 2.03 |
| Trigram uniqueness, high first | 5.79 | 5.13 | 4.48 | 3.23 | 1.96 |
| Random | 5.82 | 5.20 | 4.55 | 3.25 | 1.94 |

So for this task perplexity is not the dqp use case; a post's difficulty for the graph is about what it
implies, which a 1B language model's surprise does not track. Where perplexity could still earn a place in
dqp is drift and coverage, not routing: a new batch whose perplexity distribution under the graphed
posts' language shifts is a batch the calibration no longer covers. That is a different experiment.

## 5. Does correcting a draft save LLM work?

Not through tokens, unless the output format changes. Output is 97% of the cost; a draft adds input (cheap)
and does not shorten a full rewrite. Three things could still make drafts pay, and each is testable on 96
posts for about $3 on Opus Batch (or ten minutes on the subscription lane):

1. **Patch output.** The LLM receives the local model's feature table (and, later, a draft edge list) and
   returns only corrections plus the free-text fields it must write anyway (speakers, edge targets,
   context notes). Saving: the share of output that is unchanged features, perhaps 30 to 50% of tokens, not
   more, because the edge list with named targets is most of the graph and the local model cannot write it.
2. **Anchoring.** The risk is that the LLM keeps the draft's errors. The test: give it the true graph with
   known injected errors (10%, 25% of features flipped) and count how many survive. If survival grows with
   the error rate, the saving depends on local accuracy, and a calibrated error score decides per post
   whether a draft is offered at all.
3. **Cheaper model or lower effort.** Agreement of Sonnet 5.5 and of Opus at `effort: low` with the Opus
   default-effort graphs on the same 96 posts. Either is a 20 to 50% saving with no format change.

Design: the 96 posts of graph_v8_train_r1 (already graphed) as reference. Arms: (a) Opus from scratch again,
the noise floor that section 3 needs; (b) patch mode from the local model's features; (c) patch mode from
the reference with 10% and 25% injected errors; (d) Sonnet 5.5 from scratch; (e) Opus `effort: low` from
scratch. Per arm: output tokens per post, agreement with the reference on the 45 features, and for (c) the
survival rate of injected errors. About 600 graph calls; $3 to $4 on Batch. Needs a patch-mode prompt and
schema (a variant of exp2_graph.py's), not written yet.

## 6. Order of work

*Status 2026-12-21 evening: step 1 is done and step 2 reshaped into dqp-drawn rounds; see report/pilot-floor.md.*

1. **Pilot (small, when approved):** the 96-post test above, ~$4 or ten subscription-lane minutes. It gives
   the noise floor, the anchoring answer and the Sonnet / low-effort agreement in one batch.
2. Graph the 16,166 Latent Hatred binary posts on whichever lane the pilot favours ($66 to $123, or an
   evening on the subscription lane). Then refit the graph models on the full train split and report the
   80/10/10 macro-F1 against AmpleHate (81.9).
3. Fine-tune the graph predictor on the ~20,000 graphs, recalibrate (isotonic, dqp), redo the routing curve
   against the noise floor. Route MHS: LLM for the posts above the cut, the predictor below, starting with
   the 3-plus-rater comments.
