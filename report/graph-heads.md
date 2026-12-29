# Graph heads inside the encoder: the network labels as word-level supervision

Status: in progress, started 2026-12-29, on the program agreed after [encoder-probes.md](encoder-probes.md) (NEXT.md,
"Graph heads inside the encoder"). Three questions in order, and one check beside them.

## The question

The probes showed that ModernBERT-large's middle layers already hold most of the network labels' graph (topic and
predicate words, a predicate's argument), and the routing ceiling showed that forcing the arcs into an attention head
buys nothing. What is left is the direct test of the labels as supervision: heads on the token states that predict the
graph, trained beside the task loss, and the task read against the same backbone trained on the task alone.

1. **Measuring Hate Speech.** Vote NLL of the joint rater model with the backbone fine-tuned on the votes, the graph
   heads on the states of layer 17 and the final norm, against the same model with the heads off (0.364 over five seeds
   in encoder-probes.md, here refitted on a steadier schedule).
2. **Latent Hatred.** Macro-F1 on the literature's 80/10/10 protocol (ihl.latent.split, three seeds, macro-F1 at 0.5),
   the heads trained on Latent Hatred's own network labels, against the fine-tuned text model (78.3) and the text +
   graph stack (80.9) of [graph-vs-text.md](graph-vs-text.md) on the same splits.
3. **Transfer.** A text-to-graph encoder trained on the network labels of both corpora and no task, run over a corpus
   with no network labels (White, de Gibert 2018; D3CODE) to export a soft graph per post, read by a downstream model
   beside the text against the text alone.

Beside them: whether the relation head's vectors, trained toward the e5 embeddings of free-text relation phrases,
recover the canonical relation families without being told them.

## The heads

On the token states of each supervised layer (a parameter-free layer norm first, as in the probes):

| Head | Target | Loss |
|---|---|---|
| tags | per token: topic word, predicate word, modifier word | three sigmoids, BCE |
| nodes | a topic span's mean state -> its node (classes with 20+ training spans) | cross-entropy |
| arcs | biaffine, predicate -> argument tokens and modifier -> predicate tokens (the row token never its own target) | -log gold mass per row |
| relation | a predicate span's mean state -> a unit vector toward the e5 embedding of its relation phrase | InfoNCE against the batch's phrases (tau 0.05; other predicates of the same phrase masked out) |
| attributes | per predicate span: carriage (2), deniability (3), device (7), stance valence toward its first argument (3) | cross-entropy, averaged |

Loss: the task loss + lambda x the graph terms (summed, the top layer weighted 1 and lower supervised layers 0.5).
The arms are lambda 0 (control), 0.3, 1 and 3. The read arms add the design's reviewer read: every token is a
candidate edge gated by its predicate probability, with features from its own state, the state its argument arc
points at (the biaffine's rows as an attention) and its relation vector; on MHS the joint model sums
gate x w(h) x exp(z_j . M h) over them beside the text residual, on Latent Hatred their weighted sum joins the text
logit. read0 is the architecture with lambda 0 (no labels), read1 with lambda 1.

Code: experiments/graph_heads.py (MHS), graph_heads_lh.py (Latent Hatred), graph_export.py (the text-to-graph encoder,
the export and the White downstream), relation_space.py (the family check). Targets come from encoder_probes.py's
builder (tags, rows, spans) and graph_heads.py's predicate table (relation phrase, attributes, e5 embeddings).

## Results

### 1. Measuring Hate Speech: vote NLL with and without the heads

Five seeds of the word-graph protocol (MHS 70/10/20 by comment, test comments with 3+ raters, votes together).
The backbone is trainable from layer 14 (172M parameters) on a steadier schedule than encoder-probes.md's
(encoder 1e-5 with warm-up and linear decay, heads 1e-3, eight epochs, at least five, patience three).

| Arm | Vote NLL, mean (sd) | Each vote alone | Paired against the control [95%] |
|---|---|---|---|
| control (lambda 0) | 0.3620 (0.0051) | 0.3672 | |
| control, encoder-probes.md's schedule | 0.3640 (0.0067) | | +0.0020 [+0.0005, +0.0033] |
| word-graph parser (frozen states, wg_l01) | 0.3611 | | -0.0009 [-0.0027, +0.0009] |
| reading Opus's graph (opus_text) | 0.3582 | | -0.0038 [-0.0061, -0.0013] |
| aux01 (lambda 0.1) | 0.3614 (0.0048) | 0.3666 | -0.0006 [-0.0014, +0.0001] |
| aux03 (lambda 0.3) | 0.3633 (0.0051) | 0.3690 | +0.0013 [+0.0004, +0.0022] |
| aux1 (lambda 1) | 0.3658 (0.0053) | 0.3721 | +0.0038 [+0.0027, +0.0048], worse on every seed |

The heads at the final norm learn the graph the same at every lambda (tags 0.77 / 0.73 / 0.54, nodes 0.78, arcs
0.80 / 0.70, relation top-1 0.68, attributes 0.75 to 0.83; the same as on Latent Hatred), and the votes get worse
in proportion to the weight: level at 0.1, +0.001 at 0.3, +0.004 at 1, against a seed spread of 0.005. The labels
as an auxiliary loss buy the rater model nothing at any weight and cost it at the weights that make the heads matter
to the encoder; the probes already said the backbone held this graph. read1 and read0 were not run: the fit hung
(idle on a lock) in read1's first seed on 2026-12-29 and was stopped, with the GPU released for other work until the
labels, the architecture or the loss show more promise; `graph_heads.py fit --arms read1,read0 --seeds 5 --save`
resumes them.

### 2. Latent Hatred: macro-F1 on the 80/10/10 protocol

Three seeds of ihl.latent.split (16,312 / 2,039 / 2,040), macro-F1 at 0.5. Every layer trained at 2e-5 (the
baseline's recipe), the heads and the classifier at 1e-3, four epochs with the best validation epoch kept. The heads
are trained on Latent Hatred's own network labels (16,304 of the 16,312 training posts have one).

| Arm | Macro-F1, mean (sd) | AUC | Paired against the control, macro-F1 [95%] | AUC |
|---|---|---|---|---|
| control (lambda 0) | 77.1 (2.0) | 0.883 | | |
| aux1 (lambda 1) | 78.5 (1.0) | 0.881 | +1.35 [+0.39, +2.36] | -0.002 [-0.007, +0.003] |
| read1 (the edge read, lambda 1) | 78.4 (0.5) | 0.886 | +1.25 [+0.23, +2.25] | +0.002 [-0.003, +0.007] |
| graph-vs-text.md's text fine-tune, cached | 78.3 | 0.880 | +1.25 [+0.35, +2.15] | -0.003 |
| graph-vs-text.md's text + Opus-graph stack | 80.9 | 0.905 | +3.75 [+2.77, +4.74] | +0.022 |

The heads' own test scores at the final norm, aux1: tags F1 0.88 / 0.79 / 0.55 (topic / predicate / modifier), node
top-1 0.82, arcs 0.85 / 0.77, relation top-1 in a batch 0.69, carriage 0.79, deniability 0.79, device 0.76, valence
0.79. The control's heads, never trained, sit at chance.

Reading: the labels buy 1.3 macro-F1 over the same recipe without them and nothing in AUC; the gain is in where the
threshold falls, not in the ranking. The interval resamples test posts within each seed, so it measures test-sample
noise and not the seed's: per seed the gain is +4.2, -0.6 and +0.5 (read1 +4.2, +0.2, -0.5), and the +4.2 is the
control's seed 0, which kept its first epoch (macro-F1 74.8 at an AUC level with the others). Two of three seeds
positive and one carrying the mean: the gain is suggestive, not established. The control under this recipe lands 1.3 below the
earlier text fine-tune (the recipe differs in epochs and the best epoch is the first on two seeds), so the arms with
the heads are level with that text model and 2.4 below the stack that reads Opus's graph at test time. The edge read
adds nothing over the plain auxiliary loss (read1 against aux1 within noise).

### 3. Transfer: the soft graph on a corpus with no network labels

The text-to-graph encoder: ModernBERT-large, every layer trained, with the heads at layer 17 and the final norm on the
network labels of MHS and Latent Hatred together (57,000 posts, 5% of each held out), no task loss, three epochs
(32 minutes). Held-out heads at the final norm: tags 0.82 / 0.79 / 0.62 on MHS and 0.89 / 0.81 / 0.60 on Latent
Hatred, arcs 0.87 / 0.83, relation top-1 in a batch 0.75 and 0.73, attributes 0.78 to 0.85.

Its soft graph of a post: the tag probabilities' sums and maxima, the predicate-weighted means and maxima of the four
attribute distributions, and the predicate-weighted mean relation vector (e5 space); 1,060 numbers, no labels of the
target corpus of any kind.

**White** (de Gibert 2018, Stormfront sentences, hate against noHate; the AmpleHate driver's white_full 80/10/10
split, test 1,071 sentences, 11.7% hate; three seeds; macro-F1 at 0.5):

| Model on White | Macro-F1, mean (sd) | AUC |
|---|---|---|
| XGBoost on the frozen text embedding | 68.8 (1.4) | 0.894 |
| XGBoost on the soft graph | 74.9 (1.0) | 0.920 |
| XGBoost on both | 74.2 (0.7) | 0.920 |
| ModernBERT-large fine-tuned on White | 73.3 (3.2) | 0.930 |
| the fine-tune, recalibrated on validation | 76.0 (1.6) | 0.930 |
| stack: probit on the fine-tune's logit and the soft-graph XGBoost's, fitted on validation | 77.4 (0.8) | 0.936 |
| AmpleHate on this split, at 0.5 (amplehate.md) | 77.6 | 0.921 |

Paired over the test sentences, one resample of them shared by the three seeds (they score the same sentences): the
soft graph against the text embedding +6.1 macro-F1 [+2.1, +10.2] and +0.027 AUC [+0.007, +0.046]; the stack against
the recalibrated fine-tune +1.5 [-0.3, +3.3] and +0.006 AUC [-0.001, +0.013].

Reading: a graph read off a model that never saw a Stormfront sentence or a White label beats the same encoder's
frozen embedding by six points on its own, and may add to the fine-tuned encoder (both intervals reach just below
zero; an earlier draw resampled each seed on its own and put the AUC clear of zero, which the seeds' shared test
sentences do not allow). The stack lands level with AmpleHate's number on this split.

Caveats. The export encoder is ModernBERT-large with every layer fine-tuned on about 57,000 MHS and Latent Hatred
posts, the baseline the same model frozen, so the +6.1 mixes the graph supervision with in-domain fine-tuning; an
export model trained on those corpora's task labels with no graph heads would separate them, and has not been run.
The White split is by sentence, and 829 of the 1,071 test sentences share a forum post with a training or validation
sentence (amplehate.md), which every arm shares, so the paired differences stand and the absolute scores are likely
high. The stack and the recalibration are fitted on the validation split that also chose the booster's stopping
round and the fine-tune's epoch, a mild optimism both sides of the +1.5 share.

**D3CODE** (4,554 Jigsaw comments rated for offensiveness; joint-d3code.md's rating-level booster with the rater's
severity, 70/10/20 by comment, five seeds, vote NLL per rating averaged per test comment):

| Booster features | Vote NLL, mean (sd) | Paired against the text embedding [95%] |
|---|---|---|
| the frozen text embedding | 0.532 (0.007) | |
| the soft graph | 0.530 (0.014) | -0.002 [-0.005, +0.001] |
| embedding + soft graph | 0.529 (0.004) | -0.003 [-0.006, +0.000] |
| Opus's graph of record, 45 features (joint-d3code.md) | 0.506 (0.010) | -0.024 |

Reading: on D3CODE the soft graph is worth the text embedding, no more, and both sit 0.024 behind the graph Opus
wrote for each comment. The transfer holds where the task is hate against not (White) and not where it is a
population's offensiveness ratings, the task on which joint-d3code.md already found the edges add little beyond
the comment's position.

### The relation space recovers the canonical families

The relation head is trained toward the e5 embeddings of free-text phrases ("uses being gay as an insult toward");
it never sees the canonical inventory. The network labels tie each predicate to the earlier edges its stance accounts
for, and those edges carry a canonical family, so a test predicate whose edges fall in one family has a family label
the head was never shown. Latent Hatred, three seeds, the aux1 models' final norm: 5,400 test predicates a seed,
3,500 with one family of 19 to 22 (50+ each), majority 12%.

| Space (per predicate span) | Probe accuracy | Probe macro-F1 | k-means AMI |
|---|---|---|---|
| the relation head's unit vector (aux1) | 0.386 | 0.316 | 0.153 |
| the span's mean state, same layer (aux1) | 0.344 | 0.308 | 0.148 |
| the span's mean state, the control model | 0.284 | 0.244 | 0.092 |
| the e5 embedding of the gold phrase | 0.356 | 0.238 | 0.118 |

(logistic-regression probe, five folds grouped by post; k-means with k = the number of families.) On MHS (seed 0,
24,400 test predicates, 17,600 with one family of 40, majority 10%): the head's vector 0.343 / 0.255 / 0.166, the
aux1 states 0.264 / 0.210 / 0.145, the control's states 0.260 / 0.205 / 0.131, the gold phrase's e5 embedding 0.367
/ 0.224 / 0.166.

The head's vectors separate the families better than the states they are read from and far better than the
control's states on both corpora; against the gold phrase's own e5 embedding, the supervision's target, they are
ahead on Latent Hatred and level on MHS (ahead on macro-F1, behind on accuracy). Training toward phrase embeddings
over many posts pools the phrases that share a family: the family structure is in the learned space without the
inventory ever being shown.

## Reproduce

    HF_HUB_OFFLINE=1 uv run python experiments/graph_heads.py targets          # after encoder_probes.py targets
    HF_HUB_OFFLINE=1 uv run python experiments/graph_heads.py fit --arms control,aux1,read1,aux03,read0 --seeds 5 --save
    uv run python experiments/graph_heads.py compare
    HF_HUB_OFFLINE=1 uv run python experiments/graph_heads_lh.py targets
    HF_HUB_OFFLINE=1 uv run python experiments/graph_heads_lh.py fit --arms control,aux1,read1 --seeds 3 --save
    uv run python experiments/graph_heads_lh.py compare
    HF_HUB_OFFLINE=1 uv run python experiments/graph_export.py fit
    HF_HUB_OFFLINE=1 uv run python experiments/graph_export.py export --corpus white_full
    HF_HUB_OFFLINE=1 uv run python experiments/graph_export.py downstream --corpus white_full
    uv run python experiments/relation_space.py --corpus mhs --arm aux1 --seeds 0
    uv run python experiments/relation_space.py --corpus lh --arm aux1 --seeds 0,1,2

Results: results/exp6/graph_heads.json, graph_heads_lh.json, graph_export_white_full.json, relation_space.json.
Both drivers set TORCH_DISABLE_NATIVE_JIT=1 (see encoder-probes.md).
