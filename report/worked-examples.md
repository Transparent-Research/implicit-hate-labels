# Worked examples

The examples the reports already discuss, gathered in one place as the source list for a blog post or the paper's
figures. Each has a record in [results/examples/worked_examples.json](../results/examples/worked_examples.json)
with:
- a paraphrase of the post (never its text);
- the graph as drawn: own edges with carriage, valence, target type and node, and the pool weight where a figure
  gives it;
- the model's predictions against the observed yes share or label, and the reader terms where a figure has them;
- a one-sentence lesson, tags and a flag.

The numbers come from the results files named in each record; nothing here is new analysis. Built 2026-12-31.

**Flags.** A flag marks an example whose numbers or labels read wrong to a human reader:

- **weight_sign**: a pool weight of the wrong sign for what the edge says.
- **under_read_violence**, **under_read_hostility**: a stated violent or hostile edge that the model reads low.
- **crowd_label**: the raters' own label reads wrong.
- **crowd_divided_on_explicit**: the raters split on explicit content.

**The flag on MHS 20068.** The graph and the labels are right:
- 547 of 786 raters called the post hate;
- the call for killing Palestinians is drawn as stated, hostile, at a protected group.

What reads wrong is the pool weight w(h_e). It is free in sign and dominated by the node:
- on the reference fit, averaged over five seeds, 41% of hostile edges at protected groups carry a negative weight;
- violent hostile edges at protected groups average 0.097, against 0.119 for the rest;
- node means run from +0.64 (gay men) to -0.32 (Indian Muslims), with Palestinians at -0.12.

The post's violence is counted in the dimensions term (a.x +1.04), and the edges are corrections on top of it. The
weight on the Palestinians edge has a bootstrap interval of [-0.273, +0.085]. Four constrained arms are fitting:
sign by valence, the node out of the weight, both, and hostile edges held non-negative
([architecture-review.md](architecture-review.md), section 7). The record keeps a `refit_weights` field for their
weights.

| Id | Corpus | What it shows | Drawn or discussed | Flag |
|---|---|---|---|---|
| mhs:20068 | MHS | Praise of a politician beside calls to kill Palestinians and Muslims: the threshold carries the two readers' gap; a killing edge weighed below zero | one-graph-many-readers.md (worked figure), residuals.md s8, explanations.md s1, figures/one_graph_figure_mhs.svg | weight_sign |
| mhs:48973 | MHS | A celebrity praised with the n-word as a noun: one supportive edge, no reader reaches the cutpoint | residuals.md s3, s8, figures/one_graph_figure_miss.svg | |
| mhs:20021 | MHS | Chinese people dehumanized as insects with a slur: read at a coin toss (0.47 against 0.96) | residuals.md s4 | |
| mhs:20003 | MHS | A lynching threat under a white-power hashtag: 0.58 against 0.99; the fine-tuned text closes it | residuals.md s4 | under_read_violence |
| mhs:20012 | MHS | A quoted call for killing Black people drawn only as mockery of the speaker | residuals.md s4 | |
| mhs:20014 | MHS | An ape comparison and immigrant status as insults, drawn as implied edges and weighed low | residuals.md s4 | |
| mhs:20035 | MHS | An Asian woman told to go back: 0.32 against 0.88 | residuals.md s4 | |
| mhs:20025 | MHS | An ethnic slur for Mexicans with "losers": 0.43 against 0.95 | residuals.md s4 | |
| mhs:20023 | MHS | A slur for Asians with a call to deport or kill them: 0.66 against 0.97, text does not help | residuals.md s4 | under_read_violence |
| mhs:20020 | MHS | A call to expel immigrants: the raters' yes share climbs 0.21 to 0.81 across threshold fifths | residuals.md s4 | |
| mhs:20057 | MHS | A long antisemitic rant with calls for death, over-predicted (0.90 against 0.71) | residuals.md s4 | |
| mhs:20043 | MHS | A bare declaration of hatred of Black people: 0.30 observed, and the model has learned it | residuals.md s4 | |
| mhs:20034 | MHS | A wish of death on gay people: 57% of 791 raters say hate | residuals.md s4 | crowd_divided_on_explicit |
| mhs:20047 | MHS | A wish that the Holocaust had happened: 60% of 790 raters say hate | residuals.md s4 | crowd_divided_on_explicit |
| mhs:35196 | MHS | The n-word as address while laughing at a clip: the in-group slur cell, the text closes it | residuals.md s3 | |
| mhs:6769 | MHS | A drag performer's stage name that is a slur: a lookalike word nothing sees | residuals.md s3 | |
| mhs:36256 | MHS | A pun on an offal dish whose name is an anti-gay slur | residuals.md s3 | |
| mhs:6435 | MHS | A slur reported as received from a coworker; no edge drawn | residuals.md s3 | |
| mhs:10799 | MHS | A compliment with a disclaimer of being gay: the implied edge drawn, weighed at almost nothing | residuals.md s3 | |
| mhs:13133 | MHS | The satirical voice of an immigration officer: the graph reads the satire, the raters the surface | residuals.md s3 | |
| mhs:35317 | MHS | A mock campaign line signed "Nazi Germany" against antisemitic voters, voted hate by all | residuals.md s3 | |
| mhs:33280 | MHS | Pornographic degradation of a woman; the graph is empty | residuals.md s3 | |
| mhs:26571 | MHS | Scripture cited for gay people deserving death: the graph 0.92, all four raters no | residuals.md s3 | crowd_label |
| wikitalk_attack:att_187213339 | Wikipedia Talk attack | Hostility all in the edges: the axis places the split between two deep workers | residuals.md s8, figures/one_graph_figure_wt_attack.svg | |
| wikitalk_attack:att_198452259 | Wikipedia Talk attack | A friendly note saying Wikipedia sucks: 0.97 against 0.19 | residuals.md s6 | |
| wikitalk_attack:att_188063251 | Wikipedia Talk attack | Crude praise of an editor's speed: profanity with no hostile act | residuals.md s6 | |
| wikitalk_attack:att_203515515 | Wikipedia Talk attack | A rape synopsis naming an editor, 30% call it an attack; the pool 0.94 | residuals.md s6 | crowd_label |
| wikitalk_attack:att_288768009 | Wikipedia Talk attack | A polite insult of an editor's intelligence: the raters read the register (0.12 against 0.68) | residuals.md s6 | |
| wikitalk_attack:att_63896941 | Wikipedia Talk attack | Obscene insults and an anti-gay slur with no edge drawn | residuals.md s6 | |
| wikitalk_toxicity:tox_302593421 | Wikipedia Talk toxicity | An offer of friendship opened with an expletive: 0.90 against 0.02 | residuals.md s6 | |
| wikitalk_toxicity:tox_362126092 | Wikipedia Talk toxicity | Obscenities quoted to condemn them, read as toxic by every rater | residuals.md s6 | |
| wikitalk_toxicity:tox_277569724 | Wikipedia Talk toxicity | Shouting at the anti-vandalism bots: the hostile edge drawn, weighed at 0.19 | residuals.md s6 | |
| lh:886336942526259200 | Latent Hatred | Promotion of racism drawn as supportive edges: the edges 0.03 on a hate post | residuals.md s7 | weight_sign |
| lh:723887564633968640 | Latent Hatred | A Holocaust-denial share with stated hostile edges at Jewish people, read at 0.07 | residuals.md s7 | under_read_hostility |
| lh:939997877564248064 | Latent Hatred | "Was the judge a Muslim": an insinuation drawn as implied edges and weighed low | residuals.md s7 | |
| lh:754119296524161024 | Latent Hatred | A blessing on border agents: the edges call it hate, the crowd did not | residuals.md s7 | |
| lh:677938696637804544 | Latent Hatred | A call for a nuclear attack on Muslims labeled not hate | residuals.md s7 | crowd_label |
| lh:511145799003033600 | Latent Hatred | A claim of Jewish control of the state labeled not hate; Opus asked directly 0.92 | residuals.md s7 | crowd_label |
| lh:794803462743523328 | Latent Hatred | Immigration policy the crowd labeled hate: the edges learned the crowd, Opus the code | residuals.md s7 | |
| lh:899128695142699008 | Latent Hatred | A sarcastic insult of an individual labeled hate (irony): the edges 0.63, Opus 0.04 | residuals.md s7 | |

Forty examples, eleven flagged:
- weight_sign: 2;
- under_read_violence or under_read_hostility: 3;
- crowd_label: 4;
- crowd_divided_on_explicit: 2.

The flags split two ways. The model-side ones (weight_sign, under_read) share one cause, the free-sign, node-led pool
weight. The crowd-side ones are where the votes themselves are the thing a reader would question.
