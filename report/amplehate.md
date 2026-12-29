# AmpleHate reproduced

Status: the large-tagger reproduction and the White check (lambda 1.0 and the control, both splits) complete
2026-12-28; the base tagger scored 2026-12-29. Then AmpleHate as described, one protocol for it and our models, and
the red team (NEXT.md).

## The question

AmpleHate (Lee, Hahn, Ahn and Han, EMNLP 2025) publishes 81.46 and 81.94 macro-F1 on Implicit Hate Corpus
(bert-base-ner and bert-large-ner taggers), against 77.70 for BERT and 78.4 to 78.5 for LAHN and SharedCon. It finds
each post's explicit targets with a NER tagger and amplifies the post's [CLS] by an attention between [CLS] and
the target tokens, scaled by lambda. Our README compared our stack's 81.9 with it. The code is public (MIT), no weights are
released. Does the released code give the published number, and does the target attention carry it?

## Protocol

experiments/amplehate.py fetches the code at commit 7280e0e and drives its own train() and test functions,
unmodified, with two changes from outside, for speed: posts padded to 192 word pieces instead of 512 (the longest
has 189; padding is masked), and the NER tagger's answer kept per post (train() re-tags every training post in every
epoch; the tagger is deterministic). Split: ImpCon's refined set rebuilt by its own script (18,666 posts, one row per
post), shuffled as ImpCon shuffles it and cut 80/10/10, which gives the paper's 14,932 / 1,867 / 1,867; the split
files are not released, so the assignment is a reconstruction. bert-base-uncased, 6 epochs (the paper; the released
config says 4), batch 16, learning rate 2e-5, lambda in {0.5, 0.75, 1, 1.25, 1.5} picked per seed on validation
macro-F1 (the released selection), the decision threshold tuned on validation (0.05 to 0.95), three seeds. The
control is lambda 0: the target attention multiplied by 0, so the model is BERT's [CLS] with the same training,
split and threshold tuning.

What the released code does against the paper (NEXT.md has the detail): its test script computes weighted F1, not
macro; NER runs only in training, so every validation and test post's target is [CLS]; the target attention's
query and value are both [CLS] and its softmax runs over the batch (model.py: Q (B, d) times K^T (d, B), times V
from [CLS]), so what is added to a post's [CLS] is a mix of its 15 batchmates' projected [CLS] vectors, weighted by
how its query matches their targets' keys, and the targets' own states enter only as keys; the CoNLL-03 taggers have no group label
(group names are MISC, which is dropped) and entities are matched as whole strings against uncased word pieces. The
large tagger gives a target to 376 of 14,932 training posts (2.5%); the base tagger's hub config names its labels
LABEL_0 to LABEL_8, so it gives none.

## Results

Test split (1,867 posts, 29% implicit hate), mean of three seeds (results/exp7/amplehate_ihc_refined.json):

| Large tagger | Macro-F1, tuned threshold | Weighted F1, tuned (the released test script) | Macro-F1 at 0.5 | AUC |
|---|---|---|---|---|
| Published: AmpleHate (bert-large-ner) | 81.94 | | | |
| Published: BERT | 77.70 | | | |
| AmpleHate, released code, lambda picked on validation | 78.5 | 82.2 | 78.5 | 0.883 |
| Control: lambda 0, BERT's [CLS] | 78.7 | 82.1 | 78.1 | 0.886 |
| AmpleHate, each test post scored alone | 78.3 | 82.3 | 76.7 | 0.882 |

Per seed, macro-F1 tuned: AmpleHate 79.2, 78.2, 78.2 (lambda 0.75, 1.5, 0.5); control 78.5, 78.6, 79.2; AmpleHate
minus control +0.7, -0.4, -1.0. Validation macro-F1 by lambda (mean of three seeds): 0 78.0, 0.5 78.2, 0.75 78.1,
1 78.1, 1.25 77.8, 1.5 78.1.

1. **The published 81.94 is what the released test script computes, weighted F1.** Retrained from the released
   code, AmpleHate gives 82.2 weighted F1 and 78.5 macro-F1. The paper's table reports macro-F1 and puts 81.94
   beside macro-F1 baselines; on macro-F1 it sits with them (BERT 77.7, LAHN 78.4, SharedCon 78.5). The split
   assignment is a reconstruction and the epochs follow the paper, so the reading is the one the numbers support,
   not a confirmed account of how the table was made.
2. **The target attention adds nothing.** The lambda 0 control, BERT's [CLS] alone, matches it on every measure
   (78.7 against 78.5 macro-F1, 82.1 against 82.2 weighted, 0.886 against 0.883 AUC), and validation is flat across
   lambda. With a target in 2.5% of training posts and none at test, there is little for it to amplify.
3. **It makes a post's score depend on its batchmates.** Between batches of 16 and each post alone, 50 to 84 of
   the 1,867 test labels flip (2.7 to 4.5%), probabilities move 0.03 to 0.05 on average and up to 0.46; the
   control is unchanged (at most 3e-6). Scored one post at a time, as a deployed filter scores, macro-F1 at 0.5
   falls from 78.5 to 76.7.
4. **Our README's comparison was against a weighted F1.** Our stack's 81.9 is macro-F1 at 0.5 on our 80/10/10
   splits of all 20,391 implicit and not-hate posts, a different post set; on macro-F1 the retrained AmpleHate is
   78.5. Both on one protocol is the next step.

The base tagger (bert-base-ner), the same grid and seeds, lambda picked on validation (0.5, 1.5, 1.0):

| Base tagger | Macro-F1, tuned threshold | Weighted F1, tuned (the released test script) | Macro-F1 at 0.5 | AUC |
|---|---|---|---|---|
| Published: AmpleHate (bert-base-ner) | 81.46 | | | |
| AmpleHate, released code, lambda picked on validation | 79.0 | 82.5 | 78.4 | 0.889 |
| AmpleHate, each test post scored alone | 77.3 | 81.7 | 70.4 | 0.886 |

Per seed, macro-F1 tuned: 78.6, 78.7, 79.6; validation 78.2, 79.3, 79.1.

5. **The base tagger gives the same reading.** 82.5 weighted F1 against the published 81.46, 79.0 macro-F1 beside
   the BERT baselines and level with the large tagger's control (78.7). The tagger emits LABEL_0 to LABEL_8, so no
   training post gets a target: this run is the target attention with nothing to attend to but [CLS], a second
   control, and it scores what the large tagger does.
6. **The batch dependence is the attention's, not the targets'.** With no targets at all, 89 to 198 of 1,867 test
   labels (4.8 to 10.6%) flip between batches of 16 and each post alone, more than with the large tagger, and
   macro-F1 at 0.5 falls from 78.4 to 70.4 scored one post at a time. The mixing over batchmates' [CLS] vectors is
   what the model learns to lean on when it has no target, and a deployed filter scoring posts one at a time pays
   for it.

## Reproduce

```
uv run python experiments/amplehate.py fetch
uv run python experiments/amplehate.py data
uv run python experiments/amplehate.py coverage --dataset ihc_refined
uv run python experiments/amplehate.py fit --dataset ihc_refined
uv run python experiments/amplehate.py score --dataset ihc_refined
```

## White: the table's largest gain

AmpleHate's README table reports seven corpora; its largest gain is on White (de Gibert et al. 2018, Stormfront
sentences): 75.17 macro-F1 against 44.78 for BERT, 46.15 for SharedCon and 47.85 for LAHN, "+27%p over BERT". The
corpus has 10,944 sentences labeled hate (1,196), noHate (9,507), relation (168) and idk/skip (73); hate against
noHate is 11.2% hate, and a classifier that answers noHate for every sentence scores 0.470 macro-F1 on it. The
authors' balanced sample (sampled_train 1,914, sampled_test 478) has no such floor: one answer for everything
scores 0.333, and BERT-class models reach the 70s on it. So the published 44.78 is a baseline that collapsed to
the majority class on the full, imbalanced set, and the question is whether the target attention lifts it or the
released training does: the released train() tunes the decision threshold on validation macro-F1 after every
epoch, which alone lifts a collapsed classifier off the floor.

Protocol: the same driver (`data --white`), the released loader's generic branch (train.csv / valid.csv, post and
label), hate against noHate with relation and idk/skip dropped, shuffled with random_state 42 and cut 80/10/10
(8,562 / 1,070 / 1,071; the paper's split is not released), and the authors' balanced sample as a second dataset
(sampled_train cut 90/10 into train and valid, sampled_test as test). The large tagger only (the base tagger
gives no targets), lambda in the released grid picked on validation, the lambda 0 control, three seeds, six
epochs, batch 16, padding capped at 192 word pieces (99% of sentences are under 64 words).

Runs: lambda 1.0 (the released test config's value) and the control, three seeds each; the rest of the grid was
stopped after the six, since validation was flat across lambda on IHC and each run took 20 to 34 minutes on a
shared GPU. The large tagger finds an ORG or LOC entity in 2,135 of 8,562 training sentences, and 175 (2.0%) get
a matched target (results/exp7/amplehate_coverage_white_full.json); the gap is the whole-string match against
uncased word pieces, as on IHC.

Test split of white_full (1,071 sentences, 11.7% hate), mean of three seeds (results/exp7/amplehate_white_full.json):

| | Macro-F1, tuned threshold | Weighted F1, tuned (the released test script) | Macro-F1 at 0.5 | AUC |
|---|---|---|---|---|
| Published: AmpleHate | 75.17 | | | |
| Published: BERT / SharedCon / LAHN | 44.78 / 46.15 / 47.85 | | | |
| All noHate | 47.0 | | | |
| AmpleHate, released code, lambda 1.0 | 78.1 | 90.6 | 77.6 | 0.921 |
| Control: lambda 0, BERT's [CLS] | 77.7 | 90.8 | 77.1 | 0.910 |
| AmpleHate, each test sentence scored alone | 78.8 | 91.3 | 74.9 | 0.924 |

Per seed, macro-F1 tuned: AmpleHate 79.5, 76.0, 78.7; control 78.9, 76.6, 77.7; AmpleHate minus control +0.6,
-0.6, +1.0. Validation macro-F1: AmpleHate 77.9, 78.0, 78.9; control 80.4, 78.7, 79.2.

The authors' balanced sample (white_bal; test 478 sentences, half hate; results/exp7/amplehate_white_bal.json),
where one answer for everything scores 33.3 and the published 44.78 could not be a majority-class collapse:

| | Macro-F1, tuned threshold | Macro-F1 at 0.5 | AUC |
|---|---|---|---|
| AmpleHate, released code, lambda 1.0 | 81.0 | 80.9 | 0.893 |
| Control: lambda 0, BERT's [CLS] | 81.8 | 81.2 | 0.895 |

Per seed, macro-F1 tuned: AmpleHate 80.0, 83.3, 79.9; control 82.4, 82.0, 81.1. On the sample the published
baselines are 35 points below a BERT fine-tune, so the paper's White numbers were made on the full, imbalanced
set, and its baselines collapsed there.

1. **The +27 points over BERT is the baseline, not the method.** Trained with the released recipe and the target
   attention multiplied by zero, BERT's [CLS] scores 77.7 macro-F1 on the full set, 33 points above the published
   BERT and 2.5 above the published AmpleHate. The published baselines (44.78, 46.15, 47.85) sit at the all-noHate
   floor of 47.0 and below it: they are classifiers that answered noHate for nearly everything on an 11%-hate
   corpus. AmpleHate's released train() tunes the decision threshold on validation macro-F1 after every epoch
   (the control's thresholds: 0.15, 0.90, 0.25), which lifts any such classifier off the floor on its own.
2. **The target attention adds 0.3 macro-F1 and 0.011 AUC, within the seed spread.** With a matched target in 2%
   of training sentences and none at test, as on IHC.
3. **The numbers here exceed the published 75.17 for both systems**, so either the paper's split or its epochs
   differ from this reconstruction, or the published AmpleHate was itself partly collapsed; the reading the
   numbers support is that the White column measures threshold tuning against baselines without it.
   The split is by sentence, as the corpus is released, and de Gibert's sentences come from forum posts
   (file ids <post>_<k>): 829 of the 1,071 white_full test sentences share a post with a training or validation
   sentence and 22 repeat one verbatim ("Thanks .", "LOL"). Every system here sees the same test set, so the
   paired comparisons stand; the absolute scores are likely above what a split by post would give, and more so
   for the models that fine-tune on the text.

## Reusing the driver

The released code trains slowly for two reasons outside the model: train() calls the NER tagger on every training
post in every epoch (1.6 s of a 2.0 s step at batch 16), and every post is padded to 512 word pieces when the
longest in the corpus has 189. experiments/amplehate.py leaves the released code untouched and fixes both from
outside: a tokenizer wrapper that caps padding at 192 (Capped) and a NERTagger subclass that keeps each post's
entities in outputs/amplehate/ner_<tagger>.json across epochs and runs (cached_tagger). The outputs are the same up
to float rounding: padding is masked, and the tagger is deterministic.

| | Step, batch 16 | One run, 6 epochs on 14,932 posts | The 33-run grid here |
|---|---|---|---|
| Released code | 2.0 s | about 3.1 h | about 100 h |
| Driver | 0.2 s (median 5.0 steps/s over the grid) | 19 min | 10.5 h |

Anyone retraining AmpleHate can use the driver as it stands: `fetch` clones the pinned commit, `data` rebuilds the
paper's refined split (the sizes match the paper; the assignment is a reconstruction, since the split files are not
released) or our 80/10/10 splits, `fit` runs the grid and skips finished runs, `score` reports macro-F1, weighted F1
and AUC at batch 16 and at batch 1. The two speedups are the Capped and cached_tagger classes and apply to any
driver of the released train(): swap TR.NERTagger for cached_tagger(TR.NERTagger, name) and wrap the tokenizer. What
they do not change: the target attention still softmaxes over the batch, so scoring a post alone differs from
scoring it in sixteen (the score step measures both), and NER still runs only in training.
