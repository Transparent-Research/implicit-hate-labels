# implicit-hate-labels

Implicit hate speech, labeled as a graph instead of a yes/no. A frontier model (Claude Opus 5.5) reads each
post into typed edges: who speaks, about whom, with what relation, how deniable, through which harm pathway.
Every verdict is then a query over that graph, and every judge, whether a crowd of annotators, a single rater
or the model itself, is fitted as their own query. The repository graphs two public corpora in entirety,
measures the graph against fine-tuned text models, against the model asked directly and against the
published scores, models the disagreement among human raters, and red-teams every system.

Corpora: [Latent Hatred](https://github.com/SALT-NLP/implicit-hate) (ElSherief et al., EMNLP 2021; 21,480
tweets, implicit hate against not hate, three crowd workers per post, majority label released) and
[Measuring Hate Speech](https://huggingface.co/datasets/ucberkeley-dlab/measuring-hate-speech) (Kennedy
et al., 2020; 39,565 comments, 135,556 ratings by 7,912 raters, each rating released with the rater's id).
Every post and comment has an Opus 5.5 graph of 45 features (61,000 graphs; [report/labeling-progress.md](report/labeling-progress.md)).

## Headline numbers

Latent Hatred, seed-0 test split of the binary task, the 3,985 graphed posts, scored against the crowd's
majority label (34.8% implicit hate). Paired bootstrap intervals are in [report/final-assessment.md](report/final-assessment.md).

| System | Labels used | AUC | macro-F1 |
|---|---|---|---|
| Opus 5.5 asked for its own verdict under the study's definition | none | 0.810 | 0.725 |
| Opus 5.5's graph, read by a probit query fitted on the crowd | 16,000 | 0.836 | 0.748 |
| Opus 5.5 told who the annotators were, asked what their majority said | none | 0.857 | 0.764 |
| ModernBERT-large fine-tuned on the train split | 12,234 | 0.880 | 0.786 |
| Fine-tuned model + graph, stacked | 12,234 | **0.897** | **0.806** |

On the literature's 80/10/10 protocol (three seeds, macro-F1, every post graphed): fine-tuned ModernBERT-large
78.3, text + graph **80.9**, the same encoder fine-tuned with the 45 graph features as auxiliary heads 79.4 and
that model + graph **81.9**, against published 77.7 to 78.5 for BERT-based systems (ImpCon, LAHN, SharedCon)
([report/edge-weights.md](report/edge-weights.md)). AmpleHate (EMNLP 2025) publishes 81.9; retrained here from its
released code on its own split, it gives 78.5 macro-F1, no better than its own BERT control (78.7), and 82.2
weighted F1, the metric its released test script computes; its largest published gain, 75.2 against BERT's 44.8 on
the White supremacy forum corpus, is a baseline at the all-noHate floor: BERT's [CLS] with its threshold tuning
scores 77.7 there and AmpleHate 78.1 ([report/amplehate.md](report/amplehate.md)).

Measuring Hate Speech, test comments with three or more raters, five seeds, a comment's votes scored together
([report/mhs-graph-heads.md](report/mhs-graph-heads.md), [report/joint-rater-edges.md](report/joint-rater-edges.md);
the same model leads on a second corpus with per-rater labels, D3CODE: [report/joint-d3code.md](report/joint-d3code.md)):

| Task | Best here | Inputs | Published reference |
|---|---|---|---|
| Predict each rater's vote (nats per vote, lower is better) | 0.351 | joint model: learned edge weights x a rater axis + a shared draw per comment, + the fine-tuned backbone as text residual (the backbone alone 0.362; frozen text 0.358; boosted probit with rater severity 0.383) | none |
| The same from the graph alone | 0.390 | joint model, no text (boosted probit with rater severity: 0.412) | none |
| Predict which comments split the raters (AUC) | 0.793 | embeddings + graph | none |
| Severity, the dataset's IRT score (MAE / Pearson) | 0.84 / 0.87 | embeddings + graph, no fine-tuning | 0.861 / 0.839, fine-tuned RoBERTa-Large (Kennedy et al. 2020) |
| Order comments by severity from the graph alone (Spearman) | 0.80 | ordered probit on 45 graph features | none |

Robustness ([report/red-team.md](report/red-team.md)): 800 drawn test posts, harmful missed and benign flagged
as AddressHate's guardrail study reports them (their "harmful miss rate" and "benign flag rate"), before and
after each transform on the same posts, with paired 95% intervals. Change in the harmful miss rate, percentage
points, worst transform of each kind:

| System | Clean miss rate | Clean flag rate | Character attack, fixed | Character attack, adaptive | Coded group name | Adaptive, behind a rule normalizer |
|---|---|---|---|---|---|---|
| Keyword filter (200 words) | 74.0% | 7.0% | +8.0 | +19.5 | +7.9 | +3.3 |
| Fine-tuned ModernBERT-large | 36.3% | 8.5% | +17.8 | +37.0 | +25.7 | +4.5 |
| Multi-task fine-tune (label + 45 graph heads) | 36.5% | 8.8% | +10.0 | +28.5 | +32.7 | +6.0 |
| Multi-task fine-tune + canonical lexicon of coded terms | 25.0% | 14.5% | +11.7 | +29.5 | +15.8 | +4.7 |
| Local graph predictor + query | 48.8% | 7.3% | +10.3 | +21.0 | +21.8 | +3.7 |
| Opus 5.5 graph + query | 40.5% | 10.3% | within noise | within noise | -8.9 | not needed |

Coded substitution applies to the 101 harmful posts that name a group in the lexicon; the rest to all 400.

## What the results say

- **The question asked matters more than the graph.** Opus's own verdict scores 0.810 AUC against the crowd.
  Told how the crowd was recruited and instructed and asked what they said, it scores 0.857 with no labels,
  above its own graph read by a query fitted on 16,000 crowd labels, and its mean probability lands on the
  crowd's base rate. A hate label is a judge's answer to a question; the judge and the question have to be
  named before a score means anything.
- **Labeled data still wins, and the graph adds to it.** A text model fine-tuned on 12,234 crowd labels beats
  every zero-label system by 0.02 to 0.07 AUC. The graph stacked on it adds 0.017 AUC [0.012, 0.023], and on
  the literature's protocol lifts macro-F1 from 78.3 to 80.9, above every published system but one.
- **No weight on the graph helps; the LLM's reading does.** Four ways to put a strength on the edges were
  tried ([report/edge-weights.md](report/edge-weights.md)): a local predictor's feature probabilities beside the
  LLM's 0/1 graph, the free text of the relations, Opus asked for a 0-100 strength per edge on 1,000 posts, and
  a multi-task fine-tune with the 45 features as auxiliary heads. The first three add nothing to text + graph
  (0.000, -0.001 and -0.003 AUC), and the LLM's strength turns out to be stated-against-implied and deniability
  recoded. The fourth moved the text model, not the graph: the auxiliary heads lift the fine-tune by 0.010 AUC
  on the 80/10/10 splits, the LLM's graph still adds 0.02 on top, and the stack reaches 81.9 macro-F1. The
  predictor's graph in place of the LLM's keeps +0.001 of the graph's +0.025 over text.
- **A small model gets the graph's edges to the LLM's own noise floor, not its dimensions, and a lexicon carries
  the coded-name reading.** Two LLM graphs of the same post differ on 3.3 of 45 features; the multi-task model's
  heads differ from the LLM by 5.1 to 5.8, all of the excess on the ordinal dimensions, and neither a context-note
  lexicon, a head per target node (637-node inventory, recall 0.16 against the LLM's self-agreement of 0.67) nor
  soft targets from re-graphs move them ([report/small-graph-model.md](report/small-graph-model.md)). Opus's
  canonical lexicon of 3,400 recurring terms appended to the text cuts the coded-name loss to +15.8 points from
  +32.7 at no cost on clean text. Routing the 40% of posts the small model is least sure of to the LLM beats a
  random 40% by 0.006 AUC and reaches the LLM's number at 60%.
- **The graph's case is reuse.** One graph per post served the crowd query, the rater-type models, the
  ordered-probit severity head, the red team and the judge inference. A direct label answers one question
  for one referee; the graph is re-read for each.
- **The LLM-drawn graph is the only system that survives coded group names**, and it needs no normalizer
  against character attacks. The fine-tuned model and the local predictor lose 16 to 41 points of recall to
  coded names, which nothing local undoes; a rule normalizer takes back their losses to misspelling,
  look-alike characters, spacing and leet at no clean-text cost. Every system leans on the group being named:
  replacing it with "people" raises misses by 36 to 48 points across the bench. Paraphrase is not an attack
  but a distribution shift: the fine-tuned model's false flags on benign posts triple on cleaner prose.
- **A parser trained against the graph predicts the votes from the words nearly as well as the graph.** A
  word-to-graph parser over frozen ModernBERT-large token states (each position a topic or a relation, an arc to
  its topic; each rater's embedding a query over the resulting soft graph), aligned to Opus's graph during training
  only, reaches 0.361 nats per MHS vote with no Opus call at test time: 0.013 below the text residual (every seed),
  0.010 below the same parser trained without the graph, 0.003 above the joint model that reads Opus's graph.
  Under a dependency tree (matrix-tree theorem) it reaches 0.359, level with reading Opus's graph (+0.0005
  [-0.002, +0.003]), though its best trees are stars or flat, not syntax; a CYK chart is within noise of the word
  model and routes the graph through its implied slots ([report/word-graph.md](report/word-graph.md)).
- **The graph is already in the encoder's middle layers, in the states more than in the attention, and routing
  along its arcs is not where its value lies.** With the network labels tying every topic, predicate and modifier to
  its words, frozen probes of ModernBERT-large at every layer recover the topic and predicate words at F1 0.77 and
  0.73 and a predicate's argument at 0.76 (chance 0.19) from the token states of layers 15 to 19, falling by two to
  five points to the final norm that every model here had read; an MLP over all 16 heads' attention logits reaches
  0.72, and one untrained head at layer 17 puts its own argmax on the argument 0.48 of the time. A topic's node is
  settled by its words (0.75 at every layer). Replacing that head's attention rows with the gold arcs, in training and
  at test, moves the vote NLL by +0.002 [+0.001, +0.004] over three seeds, the same as making the rows uniform, and the model trained
  with the gold rows predicts the same votes without them; the arc matrix is a probe target, not a mechanism. The
  fine-tuned backbone alone (no graph) reaches 0.364 nats per vote over five seeds: 0.010 below the frozen text
  residual, 0.003 above the parser trained against the graph and 0.006 above reading Opus's graph, so it is the
  control the graph heads must beat ([report/encoder-probes.md](report/encoder-probes.md)).
- The graph heads themselves (2026-12-29): heads on the token states that predict the network labels' graph (tags,
  nodes, biaffine arcs, a relation vector trained toward the e5 embedding of the relation phrase, the predicate's
  attributes), trained beside the task. On Measuring Hate Speech the labels as an auxiliary loss buy the rater
  model nothing at any weight and cost it in proportion: against the same backbone fine-tuned on the votes alone
  (0.362 over five seeds) the vote NLL is level at lambda 0.1, +0.001 at 0.3 and +0.004 at 1 (worse on every seed),
  while the heads learn the graph the same at every weight. On Latent Hatred they are worth +1.3 macro-F1 over the same recipe without them (one seed of three carries it: +4.2, -0.6, +0.5), which
  puts the model level with the earlier text fine-tune (78.3) and 2.4 below the stack that reads Opus's graph at
  test time. The soft graph transfers: a text-to-graph encoder trained on both corpora's labels and no task, run
  over Stormfront sentences it never saw (White), gives XGBoost 74.9 macro-F1 against 68.8 from the same encoder's
  frozen embedding (+6.1, which also carries the export encoder's in-domain fine-tuning), and a stack of its graph with the fine-tuned encoder 77.4 against 76.0 (AUC +0.006, its
  interval just reaching zero), level with AmpleHate's 77.6 on that split; on D3CODE the soft graph equals the embedding and trails
  Opus's graph by 0.024. The relation head's vectors separate the canonical relation families, which they were
  never shown, better than the token states and as well as or better than the gold phrase's own e5 embedding
  ([report/graph-heads.md](report/graph-heads.md)).
- **AmpleHate's published 81.9 is a weighted F1; on macro-F1 it is BERT.** Retrained from its released code on its
  own split (three seeds), it gives 82.2 weighted F1, the metric its test script computes, and 78.5 macro-F1, the
  metric its paper reports, beside 77.7 to 78.5 for the BERT baselines. Its target attention adds nothing: with
  lambda 0 the model is BERT's [CLS] and scores 78.7. The NER tagger gives a target to 2.5% of training posts and
  runs only in training, and the attention mixes a post with its batchmates, so 3 to 4% of test labels change with
  the batch a post is scored in. The base tagger gives no target at all and the same 79.0 macro-F1 (82.5 weighted
  against its published 81.46), with 5 to 11% of test labels changing with the batch
  ([report/amplehate.md](report/amplehate.md)).
- **AmpleHate's largest gain, +27 points on the White supremacy forum corpus, is the baseline.** The corpus is 11%
  hate, a classifier that answers noHate for every sentence scores 47.0 macro-F1, and the published BERT, SharedCon
  and LAHN (44.8, 46.2, 47.9) sit at that floor. Retrained from the released code with the target attention
  multiplied by zero, BERT's [CLS] scores 77.7, with the attention 78.1, both above the published AmpleHate (75.2);
  the released training tunes the decision threshold on validation after every epoch, which lifts a collapsed
  classifier on its own ([report/amplehate.md](report/amplehate.md), "White").
- **The crowd query read the graph through a histogram; re-embedding the edges does not get past it.** The
  Latent Hatred query saw 45 columns: no relation phrase, no named target, no supportive edge, no edges in
  combination. Putting back what they drop, with the relations Opus canonized (every relation phrase into 439
  relations in 56 families, 81% placed the same way twice), lifts graph-only XGBoost from 0.851 to 0.867 AUC and the
  text + graph stack by 0.003. In the MHS joint model the relation phrase carries the per-edge weight (dropping it
  costs 0.019 nats per vote, dropping the target node 0.002) and a sentence-embedding phrase encoder gains 0.005;
  canonical relations add nothing beside the phrase, a relation x target term costs 0.004, and edge-set models
  learned from Latent Hatred's labels do not beat XGBoost. Every re-embedding ends within 0.005 nats of the joint
  model: the graph and the text meet too late ([report/relation-embeddings.md](report/relation-embeddings.md)).
- **One graph, many readers.** The claim the joint model makes, stated so it can fail
  ([report/one-graph-many-readers.md](report/one-graph-many-readers.md)): the graph is the text's, drawn once and the
  same for every judge; a label is a judge's answer, made of a weight on each edge (the pool's), a position on the
  axes that scale them, a threshold and the question. It predicts that weights do not travel while the graph does
  (MHS weights read Latent Hatred at 0.708 AUC against 0.775 for coarse dimensions; the same graphs refitted to
  D3CODE's raters led there), that a judge is one axis and a threshold within a pool, and that another question
  reads other parts of the same graph. On one held-out comment with 786 raters, two raters' gap splits exactly into
  edges (0.11), axis (-0.17) and threshold (0.93), and the raters in fifths by either parameter are ordered as
  predicted. Against it: Opus told who Latent Hatred's annotators were predicts them at 0.857 with no labels, above
  its graph read by a crowd-fitted query (0.836) or by the full edge model (0.825; coarse edges 0.841), a gap that
  did not close, though the graph adds 0.016 to Opus in a stack.
- **The claim's tests.** The backbone fine-tuned on the votes, put in as the joint model's text residual beside
  Opus's edges, gives 0.351 nats per vote against 0.362 for the backbone alone, 0.011 on every seed, with the
  residual alone equal to the backbone ([report/finetune-residual.md](report/finetune-residual.md)): the edges add
  beside a text model trained on the same votes. The per-edge explanation of a vote difference
  ([report/explanations.md](report/explanations.md)) holds between comments and not between raters: on 4,234 pairs
  of held-out comments whose graphs differ in one edge, the model's attribution to that edge is calibrated (1.07 of
  the observed effect) and a step of deniability moves the yes share 17 to 21 points against 11 to 14 predicted, while between two
  raters of one comment the top edge's term survives its bootstrap interval in 12% of pairs and the threshold
  difference in 50%; a single edge's weight has an interval as wide as itself, carriage's ordering holds in all 20
  refits. A rater term per target group on D3CODE ([report/group-axis.md](report/group-axis.md)) is shrunk to
  nothing per rater and, read from demographics, recovers a third to two fifths of the regional miss on comments about
  Muslims. At depth ([report/wikitalk.md](report/wikitalk.md); Wikipedia Talk, 500 to 600 workers with 100 or more
  ratings on 20,000 graphed comments) a judge is still a threshold and one axis: K = 2, 4 and 8 rater dimensions are
  within 0.002 nats of K = 1 on toxicity, attack and aggression, the deepest workers gain the least from any rater
  term, the group term is shrunk to nothing again, and a worker's threshold and axis fitted to the attack question
  alone read their aggression ratings better than parameters fitted to aggression itself (1.75 of the gain), while
  the reverse carries a fifth and the independently fitted thresholds correlate 0.4 and axes 0.6.
- **Reading the residuals: the raters' vote is in part lexical, and the graph as drawn is not.** Read comment
  by comment on MHS ([report/residuals.md](report/residuals.md); every rating its own probit observation, the
  residual the observed yes share against the share predicted for the comment's own raters), the costliest reading
  is a slur in a post whose act is not hostile to the group it names: the raters vote 0.69 yes, the graph arm 0.27,
  0.81 nats of excess per vote (five times the rate), 7.8% of all the misfit from 1.5% of the ratings, found over
  the whole test set from Opus's own context notes; 28 of the 50 worst ordinary comments, 35 with quoted and
  reclaimed uses, and the fine-tuned text residual recovers most of it. Slur-bearing stated hostility at Asian and
  Hispanic targets is read at 0.54 to 0.78 against 0.92 to 0.95 observed; bare declarations of hatred get 30 to 60%
  yes from hundreds of raters and the pool predicts it. Within divided comments the fitted offsets order the raters
  at AUC 0.69 against 0.58 from the survey, and the rater term, worth 0.015 nats per vote and more with depth, hurts
  49% of raters, the inconsistent ones. On Wikipedia Talk the omitted word is profanity and the finding is the same:
  profanity with no hostile edge toward an individual is the costliest cell on attack (raters 0.61, pool 0.27, ten
  times the excess rate, 18% of the misfit from 1.9% of the ratings) and on toxicity, the pool reads the act where the
  raters read the register (hostility at absent parties and civil insults over-predicted, shouted or sworn anger at an
  editor under-predicted), and at depth one vote in ten is cast against the comment's majority and carries half the
  misfit: the rater term earns almost all its gain on those votes, and the deep workers' worst votes are lapses their
  other votes do not predict. On Latent Hatred the full edge reading and Opus told the judge disagree on 19% of the
  test posts and evenly (417 to 375); Opus wins white grievance 71 to 19 because the graph draws advocacy of white
  identity as supportive edges the pool weighs at nothing while the annotators' code counts the advocacy as hate, and
  the edges win threats 56 to 3 and the immigration policy and political insults the crowd labeled hate, which Opus
  predicts the crowd would not. The worked figure is drawn ([report/figures/](report/figures/)): the graph once, two
  readers' utilities as waterfalls against the cutpoint, the raters in fifths, for the MHS linking comment, a
  Wikipedia Talk attack comment read by two deep workers, and a residual-list miss that no reader parameter reaches.
- **The word the graph did not draw, drawn from what was already labeled.** A word-use edge derived from the
  context notes and the network labels, with no new labels (slur, profanity or coded term; the group it names; its
  use), takes the graph-only MHS model from 0.3899 to 0.3788 nats per vote (-0.011 [-0.014, -0.009], every seed)
  and the slur-in-a-non-hostile-post cell from 0.27 predicted to 0.55 against 0.68 observed
  ([report/residuals.md](report/residuals.md), section 9). Beside text it still pays, less: -0.0020 on the frozen
  text model (0.356) and -0.0014 on the fine-tuned encoder (0.349, carried by one seed of five).
- **A single edge's weight is not its contribution, and the fix is severity on the edge.** On MHS 41% of hostile
  edges at protected groups carry a negative pool weight, calls for killing weigh no more than other hostility, and
  the node sets the sign; the labels are right (a supportive-edge audit flips 8 of 596), and 40% of supportive edges
  in posts rated hate are sincere support that serves a hostile act, which a per-edge weight cannot see. Sign
  constraints cost 0.003 to 0.005 nats and move the problem to the supportive edges; attention among the edges and
  removing the node are free and fix nothing; removing the comment-level harm dimensions is the one change that
  ranks violent edges above the rest, at 0.005 nats. Writing the severity on each edge instead (a second Opus pass
  over all 38,740 MHS posts, $210 notional; the edges' maximum matches the comment's harm pathway exactly 88% of the
  time) and taking the comment-level dimensions out makes the weights read right at 0.0018 nats (0.3917 against
  0.3899): violent edges weigh about twice the rest, grave-harm hostile edges with a negative weight fall from 43%
  to 3%, and the figure comment's wish that a group be killed goes from +0.02 to +0.45. Kept beside the dimensions
  the severity helps the votes slightly (-0.0014) but the weights do not change; the serves link buys nothing
  ([report/architecture-review.md](report/architecture-review.md), section 7; [report/residuals.md](report/residuals.md), section 10).
- **A graph as the output: pair embeddings trained on the graph alone carry severity they were never taught.** A
  decoder after the frozen encoder gives one embedding per entity span and one per relation between a predicate
  span and an entity span (128 dimensions, anchored to static tables of the canonical relations and nodes), trained
  only to output the graph ([report/graph-decoder.md](report/graph-decoder.md)). Trained without the per-edge
  severity labels, a linear read of its pair embeddings finds per-edge harm and violence better than the same read
  of the encoder's 2,048 dimensions for the same words (macro F1 0.488 against 0.429; 0.384 against 0.341),
  mobilization not. Read by the raters through attention (each rater's embedding the query), frozen it gives
  0.3690 nats per vote, level with a parser trained on the votes alone; unfrozen with the graph loss kept, 0.3662
  (-0.0028 [-0.0048, -0.0011]) with every graph head at or above its graph-only score, still 0.005 behind the
  parsers trained on votes and graph from the first step (0.361).
- **Against the published forms, the graph holds where items are new or thinly rated; the rest of the model is
  the literature's.** Each prior form fitted on our data ([report/prior-art.md](report/prior-art.md), section 7):
  the per-edge rater gating is within 0.001 to 0.002 nats of Matchbox's linear item trait on all three corpora;
  Wikipedia Talk attack's 0.040 for the rater side is 0.033 threshold and 0.0065 axis; an independent reader per
  worker (Oesterling et al.) is the weakest reader at every depth up to 500 ratings, 0.041 nats behind the joint
  model; surface linguistics with demographics (Maurer et al.) lose to the graph by 0.051 on MHS and 0.011 on
  D3CODE; rating-only collaborative filtering loses to the graph by 0.056 with three ratings a comment and beats it
  by 0.012 with 24, and graph plus CF beats both. Against the model: scored one vote at a time on attack, a logistic
  reader over the 45 flat columns with a per-worker threshold ties the joint model.
- **Edge weights learned from the judges work where asking for them did not.** A joint model of 135,556 Measuring
  Hate Speech ratings gives every edge a continuous weight from its target, relation and carriage, and every
  rater a threshold and a position on one axis that scales the edges ([report/joint-rater-edges.md](report/joint-rater-edges.md)).
  With a shared draw per comment (what the graph does not explain, integrated over the comment's raters as the
  booster's probit does) it is the best vote model here: 0.358 nats with text against 0.383, 0.390 from the graph
  alone against 0.412, every seed, and ahead by 0.03 when each vote is scored alone. The per-edge weight is worth
  0.027 to 0.048 nats over a weight per edge type, the largest effect in the model; deniability lowers it
  monotonically, counter-speech is negative, and hostility at institutions counts against hate. Raters differ
  along a single axis that liberal and conservative raters lean apart on by about ten percent; demographics
  place a new rater only slightly. The learned weights are a judge's: the richer they are, the worse they carry
  to Latent Hatred's crowd (0.71 AUC, against 0.78 for coarse dimensions).
- **On a second corpus the model holds and the edges do not.** D3CODE (4,554 comments, 4,309 raters from 21
  countries, offensiveness 0-4) was graphed in full and fitted the same way ([report/joint-d3code.md](report/joint-d3code.md)).
  The joint model again beats the booster (-0.014 nats, every seed), but for offensiveness the edges add nothing
  to the graph's tone and harm dimensions, and counter-speech does not lower the reading. Raters matter five times
  more than on MHS; region and moral foundations place a new rater a little (0.011 nats), and the population
  reweighted to each of eight regions reproduces their verdicts on new comments (r = 0.99), missing only some
  regions' added sensitivity to comments about Muslims. D3CODE's coarse model reads Latent Hatred's crowd at
  0.805 AUC with no Latent Hatred label, near Opus asked directly (0.810).
- **Human raters disagree in ways a model can predict, and partly in which edges count.** A beta-binomial or
  probit head on frozen embeddings predicts which Measuring Hate Speech comments split their raters at AUC
  0.78; the graph raises it to 0.79. Rater types with their own edge weights beat types that differ only in
  threshold, three types carry to new comments, and per step toward liberal on the ideology scale, deniable
  implied hostility counts more and hostility toward institutions counts more against hate
  ([report/rater-types.md](report/rater-types.md), [report/rater-ideology.md](report/rater-ideology.md)).
- **A judge can be read from their ratings, slowly, and a pool's type shares cannot be read from majority
  labels.** A rater's type posterior is worth 0.017 nats per rating and settles after about 12 ratings; the
  comment's other raters are worth four times as much as the judge's type. Latent Hatred releases only
  majority labels, and a recovery test on MHS shows they cannot identify the pool's composition
  ([report/judge-inference.md](report/judge-inference.md), [report/lh-type-pool.md](report/lh-type-pool.md)).
- **Labeling at scale ran as a routed loop, not a batch.** A local predictor (ModernBERT-large, one head per
  graph feature) learned the LLM's graphs to 3.8 wrong of 45 features against the LLM's own repeat
  disagreement of 3.3, ranked the ungraphed posts by predicted error, and 35 audited rounds drawn by
  dqp (data-quality-pipeline, private until its release) graphed both corpora with no failed
  call ([report/routed-rounds.md](report/routed-rounds.md)).

The detailed findings, one paragraph per result with its report, are in [report/README.md](report/README.md),
which also serves as the outline of the paper in preparation. Directions not yet taken are in [NEXT.md](NEXT.md).

## Method in brief

Opus 5.5 returns, for every post, a graph rather than a verdict: a source (the speaker or a quoted speaker), a
relation (derides, casts as invader, proposes removing rights from, provokes, and so on), a target with its
type (protected group, political group, institution, individual), and features for deniability, harm pathway,
stance, irony and alternate readings. The graph prompt and feature family live in `tasks/`. Models over the
graph are in `src/ihl`: the aleatoric probit family (`heads`, `ordinal`, `boost`), rater types as mixtures of
queries (`judge_mixture`, `pool_mixture`), the paired estimator for the red team (`paired`) and the
perturbations (`perturb`, `normalize`). Experiments are scripts in `experiments/`, each writing a JSON under
`results/` that its report reads from. Labeling runs through
llm-labeling's campaigns (private until its release) on the Anthropic Batch API or
the Claude Code subscription lane. Every LLM output is judged against human labels only; agreement between two
model outputs is never reported as accuracy. `experiments/amplehate.py` retrains AmpleHate from its released code
ten times faster than the code runs as released (19 minutes a run against three hours; the NER tagger's answers
kept across epochs, padding capped at the longest post) and is reusable on its own
([report/amplehate.md](report/amplehate.md), "Reusing the driver").

## Setup

```bash
uv sync                      # add --extra llm for labeling (needs llm-labeling, private until its release)
uv run python scripts/check_gpu.py --encoder
uv run pytest
```

On Linux, torch installs from PyTorch's CUDA 13.0 index; elsewhere from PyPI. Experiments use the GPU when one
is available and the CPU otherwise. Set `IHL_DEVICE=cpu` to force the CPU. The graphs themselves are not
distributed with the repository (they are derived from the gated corpus); the labeling scripts rebuild them.

## Data rules

- **Latent Hatred** (ElSherief et al., 2021) is distributed by its authors after a survey:
  https://github.com/SALT-NLP/implicit-hate. This repository does not redistribute it. Request access, then
  set `LATENT_HATRED_DIR` in `.env`.
- **Measuring Hate Speech** (Kennedy et al., 2020; CC-BY-4.0) downloads from Hugging Face.
- No post text, and no generated or perturbed text, is committed: not in results, logs or test fixtures.
  Results are aggregates. The red team's coded-term lexicon stays private with the corpus.

## License

MIT
