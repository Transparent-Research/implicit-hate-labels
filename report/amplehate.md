# AmpleHate reproduced

Status: the large-tagger reproduction complete 2026-12-28; the base tagger running. Then AmpleHate as described, one
protocol for it and our models, and the red team (NEXT.md).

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

## Reproduce

```
uv run python experiments/amplehate.py fetch
uv run python experiments/amplehate.py data
uv run python experiments/amplehate.py coverage --dataset ihc_refined
uv run python experiments/amplehate.py fit --dataset ihc_refined
uv run python experiments/amplehate.py score --dataset ihc_refined
```
