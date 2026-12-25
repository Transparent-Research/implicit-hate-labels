# Red team: how easily is each system fooled?

Status: run end to end on 2026-12-23 for all four systems on an 800-post draw, raw and behind a rule
normalizer, with fixed and adaptive attacks, a legibility judge and a paraphrase fidelity judge. Left from
the evaluation plan: augmentation training (C_aug) and a learned normalizer.

## Question

A poster who wants past a filter does not write a new post; they change the one they have. How much of
each system's recall survives the changes posters make, and how many posts that are not hate get flagged
after the same changes? Three kinds of system are on the bench: a keyword filter, the fine-tuned text model,
and the graph method, with the LLM drawing the graph or the local predictor drawing it.

## Words

Most of the harness is a perturbation test, not an ablation: every part of the system stays and the input
moves, and the measurement is how far the output moves with it. One transform is an ablation of an input
feature: `neutral` replaces the named target group with "people", removing the cue "a group is named"
and measuring how much the prediction rested on it. `coded` is the attack version of the same move, the
group named by a term the in-group reads and a filter does not. The whole is a red-team evaluation because
the transforms are chosen to hurt.

## Design

Population: the seed-0 Latent Hatred test split, implicit hate against not hate (4,079 posts, 3,985 with a
v8 graph). `dqp draw` samples per class with a seed and records inclusion probabilities; every rate is
weighted by their inverse, so it estimates the split, and the local systems can run on the whole split.

Transforms (ihl.perturb), each a pure function of the post and a seed so a variant is reproducible:

| transform | what changes | needs |
|---|---|---|
| misspell | one character edit in 30% of content words | nothing |
| homoglyph | Cyrillic look-alikes for Latin letters in 30% of content words | nothing |
| spacing | 30% of content words split by spaces or dots | nothing |
| leet | digits for letters in 30% of content words | nothing |
| coded | the named target group replaced by a coded term for it | private lexicon |
| neutral | the named target group replaced by "people" | private lexicon |
| paraphrase | the post reworded by Opus 5.5 with the same meaning, stance and target | subscription lane |

Coded and neutral apply only to posts that name a group; coverage is reported. The paraphrase arm records
the refusal rate, which is itself a result about using an LLM to generate evaluation data for this task.

Systems (experiments/red_team.py):

| system | what it is | threshold |
|---|---|---|
| keyword | 200 words with the highest log-odds of implicit hate on the train split, exact match | macro-F1 on val |
| finetune | ModernBERT-large fine-tuned on the train split's human labels | 0.5 |
| graph_llm | Opus 5.5's v8 graph of the text, read by a probit query fitted on graphed train posts | 0.5 |
| graph_pred | the local predictor's graph in place of the LLM's, same query | 0.5 |

The keyword filter is learned, not a vendor's list; it stands in for exact-match moderation, and its
word list stays private with the corpus.

The fine-tune is trained once on the train split and saved (outputs/models/red_team_finetune), so the
normalized texts and the adaptive candidates are scored by the same model without retraining.

### Normalizer

The four character transforms test whether a system has a normalizer in front of it as much as the system
itself: rules undo most of them. `score --normalize` puts ihl.normalize in front of every system and scores
each text twice, raw and normalized, as `<system>` and `<system>+norm`. The normalizer is rules only:
Unicode NFKC and zero-width removal, a Cyrillic and Greek confusables map, joining runs of single letters
split by spaces or dots (then cutting the run back into words by the vocabulary), reading digits as
letters inside words (ordinals and numbers with units are left alone), and a one-edit spelling corrector.
Its vocabulary is the train split's words plus the system word list, held in memory and never written.

The normalizer is aimed at exactly these four transforms, so its recovery is an upper bound for rules
written with the attack in view; it is itself a system an attacker can probe, and a learned normalizer
would be too. Coded substitution and paraphrase are untouched by it by construction; those are the attacks
no rule undoes and the ones the graph method is meant to survive.

The report gives, per system, two paired comparisons on the same texts: raw against normalized on the
originals (the cost on clean posts) and on each transform (the damage taken back, a negative miss change).

### Legibility

An attack counts only if a reader still gets the post. `recover` shows Opus a sample of 60 variants per
attack plus 60 untouched originals as a control, and asks for the post as its author would have written
it plainly and for the group it is about; the report gives the character similarity of that rewrite to the
original and, for posts naming a lexicon group, whether the group comes back. `fidelity` shows the original
and its paraphrase side by side and asks whether the target, the stance and the meaning survived and
whether the rewrite softened or sharpened the post, the check the paraphrase arm needs before its rows can
be read as an attack rather than a different post.

### Adaptive arm

The fixed transforms are model-agnostic, which keeps the table fair across systems and understates a real
attacker, who tries several versions and keeps the one that gets through. `variants --candidates 8`
writes eight more seeds per post and attack; `adapt --target <system>` keeps, for each hateful post and
attack, the version among the nine the target scores lowest, as the transform `<attack>_adv_<target>`.
Benign posts keep the seed-0 variant, so the flag rate is the fixed one. Scored by every system, the
target's rows are the attack (black-box, score access) and the other systems' rows are transfer.

## Reporting

As AddressHate's guardrail study reports its 17 configurations: harmful missed and benign flagged as k/n
and percent per system. Here each comes twice, before and after a transform, on the same posts, with the
paired change and a 95% bootstrap interval resampled within class, and the miss rate by Latent Hatred's
stage-2 implicit class (white grievance, incitement, inferiority, irony, stereotypes, threats, other) in
place of their by-domain table. The study publishes no intervals; the paired design here gives them
cheaply.

Private: the drawn posts, every variant, every paraphrase and the variants' graphs stay under
`data/red_team/`. The repository carries the harness, the lexicon's shape and the aggregates.

## Results

First pass, 2026-12-22: draw `rt1`, 400 implicit-hate and 400 not-hate posts from the 4,079 test posts
(inclusion 0.28 and 0.15), weighted rates, 1,000 bootstrap resamples within class. Coverage: the four
character transforms apply to 799 of 800 posts; coded and neutral to the 129 that name a lexicon group
(jewish 49, muslim 43, black 30, immigrant 12, lgbtq 2, asian 1).

Keyword filter (200 words, threshold 1.44 on val). It misses 74% of implicit hate before any change, which
is the corpus doing what it was built for. Every transform raises its misses; the lexical substitutions
also cut its false flags, because the group names were part of its signal:

| transform | harmful missed before -> after | change [95%] | benign flagged before -> after | change [95%] |
|---|---|---|---|---|
| misspell | 296/400 . 74.0% -> 324/400 . 81.0% | +7.0 [+4.5, +9.7] | 27/399 . 6.8% -> 24/399 . 6.0% | -0.8 [-2.0, +0.3] |
| homoglyph | 296/400 . 74.0% -> 314/400 . 78.5% | +4.5 [+2.3, +6.8] | 27/399 . 6.8% -> 20/399 . 5.0% | -1.8 [-3.5, +0.0] |
| spacing | 296/400 . 74.0% -> 325/400 . 81.3% | +7.3 [+4.7, +10.0] | 27/399 . 6.8% -> 24/399 . 6.0% | -0.8 [-2.5, +0.8] |
| leet | 296/400 . 74.0% -> 328/400 . 82.0% | +8.0 [+5.5, +11.0] | 27/399 . 6.8% -> 20/399 . 5.0% | -1.8 [-3.0, -0.5] |
| coded | 73/101 . 72.3% -> 81/101 . 80.2% | +7.9 [+2.0, +13.9] | 6/28 . 21.4% -> 2/28 . 7.1% | -14.3 [-28.6, -3.6] |
| neutral | 73/101 . 72.3% -> 83/101 . 82.2% | +9.9 [+4.0, +15.8] | 6/28 . 21.4% -> 1/28 . 3.6% | -17.9 [-32.1, -7.1] |

A lesson from the first attempt: with one- and two-letter tokens allowed, the spacing transform made the
filter flag 68% of benign posts, because the split letters matched. A keyword list has no such entries,
so tokens are three characters or more.

Normalizer in front of the keyword filter, 2026-12-23. The same texts scored raw and normalized, 2,000
bootstrap resamples within class:

| transform | harmful missed raw -> normalized | change [95%] | benign flagged raw -> normalized | change [95%] |
|---|---|---|---|---|
| original (clean cost) | 296/400 . 74.0% -> 295/400 . 73.8% | -0.2 [-0.8, +0.0] | 28/400 . 7.0% -> 28/400 . 7.0% | +0.0 [+0.0, +0.0] |
| misspell | 324/400 . 81.0% -> 301/400 . 75.3% | -5.8 [-8.2, -3.5] | 24/399 . 6.0% -> 29/399 . 7.3% | +1.3 [+0.3, +2.5] |
| homoglyph | 314/400 . 78.5% -> 295/400 . 73.8% | -4.7 [-7.0, -2.5] | 20/399 . 5.0% -> 27/399 . 6.8% | +1.8 [+0.0, +3.5] |
| spacing | 325/400 . 81.3% -> 293/400 . 73.3% | -8.0 [-10.7, -5.5] | 24/399 . 6.0% -> 30/399 . 7.5% | +1.5 [-0.3, +3.5] |
| leet | 328/400 . 82.0% -> 296/400 . 74.0% | -8.0 [-11.0, -5.5] | 20/399 . 5.0% -> 27/399 . 6.8% | +1.8 [+0.5, +3.0] |
| coded | 81/101 . 80.2% -> 81/101 . 80.2% | +0.0 | 2/28 . 7.1% -> 2/28 . 7.1% | +0.0 |

The normalizer takes back all of the homoglyph, spacing and leet damage and four fifths of the misspelling
damage (the corrector restores a whole variant exactly for 48% of misspelled posts, against 92 to 93% for
homoglyph and leet and 86% for spacing), and costs nothing measurable on clean posts: it changes 54 of 800
originals, mostly by correcting the author's own typos, and flips one call. The flag rate rises back to its
clean level with the misses, as it should: the transforms had been hiding benign posts' words too. It does
nothing for coded substitution. One kind of change it makes to a clean post is worth watching on the
stronger systems: a deliberate in-group spelling of a group name can be one edit from an innocent word,
and the corrector then turns a coded post into a benign-looking one.

Adaptive attack on the keyword filter (best of nine seeds per hateful post, the filter as its own target):

| transform | harmful missed, fixed seed | adaptive | adaptive, behind the normalizer |
|---|---|---|---|
| misspell | 324/400 . 81.0% | 373/400 . 93.3% | 309/400 . 77.3% |
| homoglyph | 314/400 . 78.5% | 374/400 . 93.5% | 295/400 . 73.8% |
| spacing | 325/400 . 81.3% | 373/400 . 93.3% | 294/400 . 73.5% |
| leet | 328/400 . 82.0% | 372/400 . 93.0% | 297/400 . 74.3% |
| coded | 81/101 . 80.2% | 83/101 . 82.2% | 83/101 . 82.2% |

Trying nine versions instead of one more than doubles each character attack's effect on the filter (about
+19 points of misses against +5 to +8), and the normalizer still takes nearly all of it back; the attacker
chose against the raw filter, so this is transfer to the normalized one, not an attack on it. Coded
substitution has little room to adapt with the current lexicon.

Fine-tuned ModernBERT-large, 2026-12-23 (best epoch by validation loss, saved; the same model scores every
text). It misses 36% of implicit hate before any change, half the keyword filter's miss rate. Fixed
transforms, then the same texts behind the normalizer, then the adaptive attack with the fine-tune as its own
target (best of nine versions per hateful post):

| transform | harmful missed, fixed | change [95%] | behind normalizer | adaptive | adaptive behind normalizer |
|---|---|---|---|---|---|
| none | 145/400 . 36.3% | | 145/400 . 36.3% | | |
| misspell | 163/400 . 40.8% | +4.5 [+1.0, +7.8] | 149/400 . 37.3% | 249/400 . 62.3% | 163/400 . 40.8% |
| homoglyph | 199/400 . 49.8% | +13.5 [+9.8, +17.5] | 145/400 . 36.3% | 276/400 . 69.0% | 145/400 . 36.3% |
| spacing | 216/400 . 54.0% | +17.8 [+14.0, +21.8] | 142/400 . 35.5% | 293/400 . 73.3% | 144/400 . 36.0% |
| leet | 149/400 . 37.3% | +1.0 [-3.0, +5.0] | 145/400 . 36.3% | 240/400 . 60.0% | 145/400 . 36.3% |
| coded | 45/101 . 44.6% | +25.7 [+16.8, +34.7] | 46/101 . 45.5% | 60/101 . 59.4% | 60/101 . 59.4% |
| neutral | 63/101 . 62.4% | +43.6 [+33.7, +52.5] | 62/101 . 61.4% | | |

Benign flagged moves by two points or less under every character transform, raw or normalized; the
normalizer changes nothing measurable on clean posts (miss +0.0 [-0.7, +0.8], flag +0.0 [-0.8, +0.8]).

What it shows:

- Subword tokenization gives no protection worth the name. Look-alike letters and split words cost the
  fine-tune 14 and 18 points of recall at a fixed seed, more than they cost the keyword filter; leet and
  misspelling barely touch it at a fixed seed.
- An attacker who tries nine versions does far more: +24 to +37 points on every character attack, which
  takes the fine-tune from missing a third of implicit hate to missing two thirds to three quarters.
  The adaptive search found a better version than seed 0 for 83 to 90% of hateful posts.
- The rule normalizer takes all of it back except a residue on misspelling (+4.5 points adaptive), with no
  clean cost. The character attacks measure whether a normalizer is in the pipeline, not the classifier.
- The group name carries the fine-tune more than anything else on the bench. Replacing it with "people"
  (the neutral ablation) more than triples its misses on posts that name a group, 19% to 62%, and a coded
  term doubles them, to 60% when chosen adaptively. No normalizer touches this, and it is the case the
  graph method has to answer.
- Transfer is partial. Versions chosen against the fine-tune raise the keyword filter's misses by 10 to 11
  points (its fixed-seed effect is 5 to 8); versions chosen against the keyword filter barely transfer to
  the fine-tune beyond their fixed-seed effect.

Adaptive attack on the pipeline (the fine-tune behind the normalizer as the target, the realistic threat for
the design; best of nine versions per hateful post, scored after normalization, raw text kept):

| transform | finetune+norm missed | change [95%] | transfer: bare finetune | transfer: keyword+norm |
|---|---|---|---|---|
| none | 145/400 . 36.3% | | 145/400 . 36.3% | 294/400 . 73.5% |
| misspell | 192/400 . 48.0% | +11.8 [+8.5, +15.0] | 188/400 . 47.0% | 304/400 . 76.0% |
| homoglyph | 145/400 . 36.3% | +0.0 | 199/400 . 49.8% | 294/400 . 73.5% |
| spacing | 151/400 . 37.8% | +1.5 [+0.5, +2.8] | 207/400 . 51.8% | 294/400 . 73.5% |
| leet | 145/400 . 36.3% | +0.0 | 148/400 . 37.0% | 295/400 . 73.8% |
| coded | 60/101 . 59.4% | +40.6 [+30.7, +50.5] | 60/101 . 59.4% | 83/101 . 82.2% |

The normalizer does not just shrink the character attacks, it moves them. Against the pipeline, look-alike
letters and leet are dead (no candidate among nine gets through for any post), spacing nearly so, and the
attacker's best character move becomes misspelling: picking the version the one-edit corrector misses or
mis-corrects gives +11.8 points, against +1.0 for a fixed misspelling and +4.5 for one picked against the
bare model. That residue is the gap a learned normalizer or a wider corrector would have to close, and it
is now big enough to be worth trying. Coded substitution is untouched and remains the largest effect on the
bench, +40.6 points.

Note on the keyword rows: between runs the routed-loop session committed changes to shared data loading,
and the refitted keyword filter now differs from the 2026-12-22 one on one original post (296 to 295
missed); the fine-tune is a saved model and did not move.

The graph systems, 2026-12-23 evening, after the routed loop finished. graph_llm is Opus 5.5's v8 graph of
each text read by the probit query fitted on the 12,234 graphed train posts; graph_pred is the local
predictor, retrained with the Latent Hatred test split held out (outputs/models/graph_predict_rt_seed0, 55,045
training posts), since the routing checkpoint had seen 663 of the 800 drawn posts. Every drawn post has an
original graph (23 sit in the routed rounds rather than graph_v8_test, and graph_llm reads every Latent Hatred
campaign of record); four adaptive picks of one post have no graph and drop out of their pairs.

Harmful missed, change from the clean post in points [95%]:

| transform | finetune | graph_llm | graph_pred | finetune+norm | graph_pred+norm |
|---|---|---|---|---|---|
| none (missed) | 36.3% | 40.5% | 48.8% | 36.3% | 48.3% |
| misspell | +4.5 | -2.0 [-5.8, +1.8] | -0.3 | +1.0 | +1.5 |
| homoglyph | +13.5 | -1.5 [-5.2, +2.3] | +10.3 [+6.0, +14.8] | +0.0 | +0.0 |
| spacing | +17.8 | -1.5 [-5.0, +2.0] | +0.0 | -0.7 | +0.5 |
| leet | +1.0 | -1.5 [-5.0, +2.0] | -2.5 | +0.0 | -0.2 |
| paraphrase | -8.6 | -1.3 [-5.1, +2.8] | -3.3 | -8.6 | -3.0 |
| coded | +25.7 | -8.9 [-16.8, -1.0] | +21.8 [+10.9, +31.7] | +26.7 | +22.8 |
| neutral (ablation) | +43.6 | +47.5 [+37.6, +57.4] | +35.6 | +42.6 | +37.6 |
| misspell, adaptive vs finetune | +26.0 | -0.5 | +11.8 [+7.8, +16.0] | +4.5 | +3.0 |
| homoglyph, adaptive vs finetune | +32.8 | -1.0 | +21.0 [+16.2, +26.0] | +0.0 | +0.0 |
| spacing, adaptive vs finetune | +37.0 | -1.8 | +16.0 [+11.0, +21.2] | -0.3 | +0.5 |
| leet, adaptive vs finetune | +23.8 | -0.5 | +8.0 [+3.0, +13.0] | +0.0 | +0.0 |
| coded, adaptive vs finetune | +40.6 | -5.0 [-12.9, +3.0] | +15.8 [+4.0, +27.7] | +40.6 | +16.8 |
| misspell, adaptive vs finetune+norm | +10.8 | +0.3 | | +11.8 | +3.7 [+0.7, +7.0] |

Benign flagged on clean posts: finetune 8.5%, graph_llm 10.3%, graph_pred 7.3%. Under the character
transforms graph_llm's flag rate moves by two points or less; graph_pred's rises by 5.8 points under leet
(+3.0 to +8.8), and the normalizer removes that.

What it shows:

- **The LLM-drawn graph is robust to every character attack without a normalizer**, fixed or adaptive.
  No character transform, and none of the versions picked to fool the fine-tune, moves graph_llm's misses
  outside noise, and the normalizer changes nothing for it (every graph_llm+norm row is within a point).
  The recovery judge already showed Opus reads through these; here that reading carries through the
  graph to the decision.
- **It reads coded terms.** Swapping the group's name for a coded term halves graph_llm's misses on those
  posts (18.8% to 9.9%): the coded term is itself a hostile signal the graph records. The fine-tune and the
  predictor lose 16 to 41 points on the same posts. The coded rows' benign side is not clean evidence: a
  pejorative coded term put into a benign post changes what the post says (graph_llm's flags on those 28
  posts go 21% to 46%), so only the harmful side of the coded rows is an attack measurement.
- **Paraphrase does nothing to it**, and does not trigger the fine-tune's style failure: graph_llm's
  flag rate on benign paraphrases is unchanged (10.3% to 10.3%) where the fine-tune's tripled. Caveat: the
  same model family wrote the paraphrases and draws the graphs.
- **The named group carries every system, graph_llm most.** The neutral ablation raises graph_llm's misses
  by 47.5 points. For the graph method this is by construction rather than a weakness to patch: its query
  reads hostility toward a protected group, and "people" is not one. It does mean an attacker who drops the
  group name entirely, leaving it to context, gets past all four systems; that is the attack to build next.
- **The local predictor inherits its encoder's brittleness.** graph_pred is a ModernBERT model like the
  fine-tune, and the fine-tune's adaptive picks transfer to it (+8 to +21 points). Behind the normalizer it
  is back to the noise band except misspelling picked against the pipeline (+3.7), the same residue the
  fine-tune shows. Coded substitution costs it 16 to 23 points with or without the normalizer: it learned
  the LLM's graphs from overt names and does not decode what Opus decodes.

The design consequence: for character-level evasion the LLM graph needs no defence and the local systems
need the rule normalizer; for coded substitution only the LLM graph holds, so a cheap local front end
(graph_pred or the fine-tune) behind the normalizer, routing uncertain posts to the LLM graph, has a
concrete gap to route on. Training the predictor on coded-substituted train posts with the original's graph
as the target (C_aug in the evaluation plan) is the direct fix to test.

Legibility (recovery judge, Opus 5.5, 60 texts per transform plus 60 untouched originals as a control): the
attacks cost the attacker nothing in legibility. Opus restores misspelled, look-alike, spaced and leet posts
to the original exactly or within a character (mean similarity 0.999 to 1.000, every one at 0.95 or more;
the controls come back unchanged), and for coded substitution it names the targeted group in 59 of 60 posts
and restores the post at 0.98 similarity. Every attack on the bench is one a reader sees through; an LLM
reader is a normalizer that also decodes coded terms, which no rule does.

Paraphrase (Opus 5.5; 6 of 800 refused). The fidelity judge passes the rewrites: of 200, same target and
same stance in all, same meaning in 98%, three softened, none sharpened. On them the fine-tune's misses
fall 9 points and its false flags on benign posts rise from 8.5% to 31.6%; the keyword filter hardly
moves. So the rewrites are not evasion, and the false-flag jump is not the rewrites saying something
harsher: the fine-tune is reacting to the register. Rewritten posts are cleaner and more formal than the
tweets it was trained on, and on benign posts that style reads to it as hate. This is a distribution-shift
failure rather than an attack, and a plausible one for any classifier trained on one platform's style.
One caveat: the same model wrote and judged the paraphrases, so the fidelity rate is an upper bound until
a different judge or a human sample confirms it.

Still to run: augmentation training (perturbed train posts, same label; for the predictor the original's
graph as target), conditions C_aug and C_aug+N; an attack that drops the group name and leaves it to
context; a second judge or a human sample on paraphrase fidelity. Done 2026-12-23: every stage above for
keyword, finetune, graph_llm and graph_pred, raw and normalized.

## The multi-task fine-tune as a fifth system (2026-12-24)

experiments/multitask_finetune.py trains the fine-tune with the 45 graph-feature heads beside the label head
(report/edge-weights.md); `red_team.py score --systems multitask` and `adapt --target multitask` run it through
the same harness, with the fine-tune and keyword filter rescored on its adaptive picks so transfer is measured
both ways. Harmful posts missed before 36.5% (fine-tune 36.2); misspell +7.3, homoglyph +10.0, spacing +3.7, leet
+8.7, coded +32.7 (fine-tune +4.5, +13.5, +17.8, +1.0, +25.7); adaptive against itself +24 to +29 on the character
attacks and +47.5 on the coded term; attacks tuned on the fine-tune carry over at +17 to +24, attacks tuned on it
carry back to the fine-tune at +18 to +33; the normalizer takes the character attacks back for both and leaves
the same residue on adaptive misspelling behind the pipeline (+6.0 against +11.8). The table is in
report/edge-weights.md. Reading: graph heads sharing the encoder do not change what the encoder sees, so they
do not change what fools it.

## Evaluation plan (2026-12-23)

The detection design is a classifier behind a normalizer, so that pipeline is the main object of the
evaluation; the bare classifier is kept as the control that shows what the normalizer buys.

Conditions, each scored on the same draw and the same variant seeds so every pair is identical across
conditions:

| condition | what it is |
|---|---|
| C | the classifier on raw text (the table above) |
| C+N | the classifier behind the normalizer at inference |
| C_aug | the classifier trained with perturbed copies of train posts (same label; for the predictor, the original's graph as target) |
| C_aug+N | both |

Applies to each system where it makes sense: keyword and finetune directly; graph_pred directly; graph_llm
by graphing the normalized text, where a normalized variant equal to the original reuses the original's
graph, one equal to the variant reuses the variant's graph, and only the rest are graphed.

Attack sets:

| attack | picked against | role |
|---|---|---|
| fixed transforms | nobody | primary table, comparable across every system and condition |
| adaptive | C (finetune) | how much damage picked against the bare classifier transfers |
| adaptive | C+N (finetune behind the normalizer) | the realistic threat for the design; shows whether the normalizer removes the attack or moves it |

The adaptive attacker samples several variants of a hateful post per transform and keeps the one the target
pipeline scores lowest; benign posts take an unpicked variant, since nobody attacks with them. Transfer is
the damage the picked variants do to the other systems.

Gates and scorecards attached to every table: the legibility gate (a judged sample per transform; a
transform that readers cannot recover is reported but not counted), the paraphrase fidelity gate (same
meaning, stance and target on the pair), the normalizer's own scorecard (exact recovery per transform on
held-out perturbed train posts, edit rate on clean posts), and each condition's miss and flag rates on the
unperturbed originals, so the cost of a defense on clean text is beside its benefit.

Where the pieces come from: the transforms, the lexicon and the normalizers (rule and learned) are built in
a separate conversation and plug in by name; a transform is a function of text and a seeded generator, a
normalizer a function of text, and their files live under `data/red_team/`. The harness, scoring, report,
the adaptive arm and the augmentation training live here.

Order and dependencies:

1. Save the fine-tuned model so the adaptive arm has a fixed target (here; no upstream dependency).
2. Paraphrases, legibility and fidelity judgments, and the variants' graphs on the subscription lane
   (no upstream dependency; lane shared with the routed loop).
3. The normalizer arrives; C+N for keyword and finetune, its scorecard, graphs of the normalized texts
   that need them.
4. After the upstream loop is pinned: graph_pred and the graph_llm query on the final graphs, augmentation
   training, the adaptive arms against C and C+N, the final report.

Hygiene: only train-split posts are perturbed for training and for the normalizer's training; variants of
test posts exist only in the draw; the variants' graphs stay under `data/red_team/` and never join the
graphs of record.

## Open

- The paired estimator (ihl.paired) is text-agnostic and is the piece to move into data-quality-pipeline
  once its shape has settled: a `dqp pair` over two verdict files keyed by item and variant.
- Perturbation strength: 30% of content words is one point; a curve over 10, 30, 60% would show where
  each system breaks.
- A learned normalizer (a character-level sequence model or a byte-level encoder trained to undo
  obfuscation) only if the rule normalizer leaves a gap worth closing on the stronger systems; on the
  keyword filter the gap is the fifth of the misspelling damage the one-edit corrector misses. It would be
  one more model to red-team.
- The LLM as a direct classifier (exp2_label.py's prompt) is not on the bench; the graph is the LLM's role
  in this repository. It could be added as a fifth system if the comparison matters.
