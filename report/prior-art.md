# Prior art: where the joint model sits, what it concedes, what it claims

*Searched 2026-12-30 in three parallel passes (perspectivism and annotator modelling; structured meaning and LLM
annotators; the statistical and recommender lineage of the likelihood). Every entry in
[references.bib](references.bib) was fetched, not typed: ACL Anthology .bib files, doi.org content negotiation (the
publisher's record), arxiv.org/bibtex, proceedings.neurips.cc, jmlr.org, proceedings.mlr.press, mlanthology.org;
Linacre 1989 has no DOI and was confirmed against rasch.org only. Keys below are its keys. "Eq checked" means the
model equation was read in the paper; other descriptions of a model come from its abstract and should be checked
against the paper before they are written into a draft. dblp refused automated access; OpenAlex refused keyless
requests late in the day, so the forward-citation check (who cites the nearest works) is still to do (section 6).*

## 1. The model, and the part of it that is not new

    u_ij = a . x_i + sum_e w(h_e) exp(z_j . M h_e) + z_j . N x_i + b_j,      P(level) by an ordered probit on u_ij

The item-level part, a . x_i + z_j . N x_i + b_j under an ordinal link, is in print three times over, and the paper
says so in its first paragraph on the model:

| Line | Work | What it already has | What it lacks against ours |
|---|---|---|---|
| Recommenders | Matchbox `stern2009matchbox` (eq checked) | user and item features mapped linearly to traits, a feature bias, ordinal regression with user-specific thresholds: with a user one-hot and item features it is a . x_i + z_j . N x_i + per-user cutpoints | item traits linear in metadata; no per-feature gating by the user; one question |
| | RLFM, fLDA `agarwal2009regression`, `agarwal2010flda`; CTR `wang2011collaborative`; factorization machines `rendle2010factorization`; OrdRec `koren2011ordrec`; ordinal MF `paquet2011hierarchical` | factors regressed on features; per-user weights over item topics (fLDA); topic proportions plus a latent offset for papers (CTR); user threshold gaps (OrdRec) | items keep a latent residual or are latent; topics, not typed relations; no rater severity |
| Psychometrics | LLTM `fischer1973linear`; random-weights LLTM `rijmen2002random`; explanatory IRT `deboeck2004explanatory`; MRCMLM `adams1997multidimensional`; graded response `samejima1969estimation` | item difficulty as a weighted sum of item features (a . x_i); person-specific random weights on item features, which is "each reader scales each feature's weight" | full-rank random weights, not a low-rank axis; hand-coded design matrix; dichotomous or multinomial logit |
| | many-facet Rasch `linacre1989many`; hierarchical rater model `patz2002hierarchical`; multiple-rater ordinal probit `johnson1999ordinal` | rater severity on an ordinal scale with shared steps: our b_j | no rater axis, no item features |
| Ideal points | Gerrish and Blei `gerrish2011predicting` (eq checked), `gerrish2012they` (eq checked); Lauderdale and Clark `lauderdale2014scaling`; `nguyen2015tea`; `kim2018estimating`; Vafa et al. `vafa2020text` (eq checked) | bill difficulty and discrimination regressed on text topics (2011); per-lawmaker, per-issue adjustments over issue proportions (2012), which is the per-reader, per-feature scaling; exp(position x per-feature ideology) modulation (Vafa), the form of our exp(z_j . M h_e) | binary votes; topics, not relations; free per-issue vectors (2012) or no rater labels at all (Vafa); no severity |
| Crowd models | Welinder et al. `welinder2010multidimensional` (eq checked) | l_ij ~ Phi(<w_j, x_i> - tau_j): an annotator vector and threshold under a probit, "schools of thought"; z_j . N x_i + b_j nearly verbatim | x_i latent per item, so a new item cannot be scored; binary |
| | `dawid1979maximum`, `whitehill2009whose`, `raykar2010learning`, `hovy2013learning`, `passonneau2014benefits`, `paun2018comparing`, `ivey2025nutmeg`, `gantt2020natural` | rater error, competence, random effects | a single latent truth or no item features |

The MHS corpus's own model is the nearest relative on our data: a many-facet partial-credit Rasch model with a
rater severity per annotator and the comment as one scalar (`kennedy2020measuring`, eq read in the v1 PDF,
section 3.5.1: log(p_k / p_k-1) = theta_n - delta_i - alpha_j - tau_k), the corpus paper
`sachdeva2022measuring`, and rater identity by target identity interactions `sachdeva2022assessing`. Our b_j is
their alpha_j. Rasch excludes a discrimination term by design, so it has no rater axis.

## 2. The join: structured item, individual reader

No work found draws a typed relational reading of the item once, without labels, and fits each annotator as a
reader of it. The nearest, closest first:

| Work | Item side | Annotator side | Gap |
|---|---|---|---|
| `oesterling2026understanding` (FAccT 2026) | flat binary concepts mined by an LLM (about 483 on BeaverTails; a small LLM labels DICES) | an independent non-negative logistic regression or DNF rule set per annotator (DICES-350) | no relations, carriers, implicitness or deniability; no pooled weight per feature and no shared axis; binary; no hate corpora. The paper a reviewer will set beside ours. |
| `maurer2026using` (arXiv 2026) | 327 surface linguistic features plus abuse lexicons | demographics and moral foundations, random intercepts, feature x covariate interactions; on MHS and D3CODE | surface features, not semantic structure; observed covariates, not a fitted position; explanatory, not predictive |
| `hoeken2025not` (IWCS 2025) | expert sense categories for one target word | annotator id, a hatefulness ratio (threshold-like), demographics | word-level, no joint model |
| `sap2022annotators` | three curated post types | attitude scales, a per-annotator random effect | a 3-way design factor, not per-item structure |
| `sachdeva2022assessing` | latent location plus target group | severity plus identity x target interactions | target group is the only structure |
| `jradi2026attribute`, `yelkanat2026decomposing` | an LLM rates the 10 MHS attributes (Ridge rebuilds the MHS score, R2 up to 0.71) or answers 20 questions | none: the aggregate score or item-level disagreement | the item half of the join only |
| `movva2026whats` (ICLR 2026) | sparse-autoencoder features of response pairs | per-annotator weights | preferences, not labels; unstructured features |
| `chen2024pal` | learned embedding | an ideal point per user in a shared space (our z_j) | opaque features |
| `davani2023hate`, `fleisig2023majority`, `gupta2026scalable` | the target group (with stereotype content) | stereotypes, demographics, group embeddings | one structured slot |
| `kumar2021designing`; annotator-embedding models `mostafazadehdavani2022dealing`, `gordon2022jury`, `deng2023annotate`, `mokhberian2024capturing`, `orlikowski2025demographics`, `sorensen2025value` | a toxicity score or an encoder | a per-user threshold; embeddings, id tokens, text profiles | no item structure |

Structured meanings of hateful text (`sap2020social`, `elsherief2021latent`, `mathew2021hatexplain`,
`yang2023hare`, `yadav2024tox`, `zhang2023biasx`, `mendelsohn2023dogwhistles`, `zhao2025enhancing`, AMR-based
detectors) are human-annotated, aggregated to one label, or used as detector inputs; none is what an individual
annotator is modelled as reading. LLM features read by a small model (`mcinerney2023chill`,
`ludan2024interpretable`, `koh2020concept`, `nirmal2024interpretable`, `labadietamayo2025distilling`,
`balek2025llm`, `bediwy2026validating` for LLM-rated LLTM features) have one label and no raters.

Confidence: moderate to high for the ACL Anthology, FAccT, CHI and arXiv cs.CL through about November 2026; lower
for psychometrics journals, where explanatory many-facet Rasch models with item covariates were seen in search
results and not verified.

## 3. What the paper claims, given section 1

Conceded: the item-level reader (Matchbox, random-weights LLTM, Gerrish and Blei 2011) and the rater severity
(many-facet Rasch; MHS's own model). Claimed:

1. **The item enters only through a typed relational graph an LLM draws once, with no labels and no latent item
   residual** (relations in the drawer's words, who carries each, stated or implied and how deniably, valence).
   Unseen items are scored from their graph alone. Evidence: no edges +0.035 to +0.066 nats per vote; a weight per
   edge type instead of per edge +0.027 to +0.048 (joint-rater-edges.md); deniability lowers the weight
   monotonically; the attribution is calibrated on 4,234 one-edge pairs (explanations.md).
2. **The graph is reused across pools and questions with only the weights refit**, and the weights do not
   travel (one-graph-many-readers.md, prediction 1; MHS, D3CODE, Wikipedia Talk, Latent Hatred).
3. **The reader is low-dimensional**: a threshold and one axis, with K = 2 to 16 at no gain even at 428 ratings
   per worker (wikitalk.md).

The per-edge rater gating exp(z_j . M h_e), the one term without a direct precedent, is also the smallest
measured effect: the threshold alone costs +0.002 to +0.006 nats against threshold plus edge factor on MHS
(joint-rater-edges.md). The draft should not lead with it. On Wikipedia Talk attack the threshold and axis together
are worth 0.040; how that splits between them is not yet reported.

## 4. The zero-label baseline in its literature

Opus told who the annotators are (0.856 AUC on Latent Hatred's crowd label, final-assessment.md) sits against a
consistent finding that persona or demographic prompting predicts individuals poorly and an annotator's own label
history predicts them well: `hu2024quantifying` (persona variables under 10% of variance), `beck2024sensitivity`,
`sun2025sociodemographic`, `giorgi2024modeling`, `alipour2025robustness`, `piot2026self`; `jaggi2024accurate`,
`orlikowski2025demographics`, `homayounirad2026predicting`; `orlikowski2023ecological`. Ours predicts a crowd's
consensus, not individuals; the draft keeps the two apart. Simulation and LLM-annotator background:
`argyle2023one`, `santurkar2023whose`, `durmus2024measuring`, `ziems2024large`, `gilardi2023chatgpt`,
`tornberg2023chatgpt`, `masud2024hate`.

## 5. Perspectivism: the frame

`cabitza2023perspectivist`, `basile2021need`, `uma2021learning`, `plank2022problem`, `rottger2022two`,
`frenda2024perspectivist`, `fleisig2024perspectivist`, `xu2026consensus` (names disagreement-aware
interpretability as open), shared tasks `uma2021semeval`, `leonardelli2023semeval`, `leonardelli2025lewidi`;
sources of disagreement `pavlick2019inherent`, `jiang2022investigating`, `sandri2023dont`; datasets
`aroyo2023dices`, `pei2023annotator`, `davani2024d3code`, `wulczyn2017ex`, `goyal2022toxicity`; evaluation
`gordon2021disagreement`, `weerasooriya2023subjective`; pluralism `sorensen2024roadmap`.

## 6. Not yet done

- Forward citations of `oesterling2026understanding`, `maurer2026using`, `jradi2026attribute`,
  `welinder2010multidimensional`, `gerrish2012they`, `rijmen2002random` and `sachdeva2022assessing` from 2025 on:
  the best check that the join is still open. Needs an OpenAlex key (paper-atlas holds the client).
- Psychometrics: explanatory many-facet Rasch and LLTM with a rater facet (Journal of Educational Measurement,
  Psychometrika, Applied Psychological Measurement).
- Read each "eq checked"-less model description against its paper before it is written into a draft.
