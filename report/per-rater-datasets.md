# Public corpora with per-rater labels: which can host the joint rater-edge model

*Checked 2026-12-24 against each release (GitHub trees and READMEs, Hugging Face cards, figshare and OSF APIs,
Kaggle metadata); counts for small files were made from the files themselves, others are from the release README
or the paper; "unverified" marks what the release did not show. Purpose: the joint model of rater embeddings and
graph edges (joint-rater-edges.md) needs each annotator's own label with a persistent rater id, and gains from
rater demographics. Measuring Hate Speech has both; Latent Hatred releases majority labels only.*

| Dataset (year) | Items | Ratings | Rater ids | Ratings per rater | Demographics | Task | Access | Verdict |
|---|---|---|---|---|---|---|---|---|
| Measuring Hate Speech (2020), in use | 39,565 | 135,556 | 7,912 | median 17 | gender, trans, education, income, ideology, race, religion, sexuality, age | 10 ordinal survey items | open, HF | the host |
| D3CODE (2024) | 4,554 | 150,702 | 4,309 | 34-35 | age, gender, country (21), region, SES, six moral-foundation scores | 0-4 offensiveness | CC BY 4.0, GitHub | yes: best demographics outside MHS, few items to graph; graphed and fitted (joint-d3code.md) |
| Social Bias Frames (2020) | 44,671 | 117,253 worker-post pairs | 307 | median 12; 77 workers with 500+ | gender, race, politics, age, minority | offensive yes/maybe/no, intent, target group, implied stereotype | CC BY 4.0 | yes: closest domain to Latent Hatred |
| CREHate (2024) | 1,580 | 42,546 | 1,064 | median 26 | nationality (5), age, education, ethnicity, gender, politics, religion, sexual orientation | hate 0/1 | CC BY-SA 4.0 | yes: small, cross-cultural |
| Wikipedia Talk Toxicity (2017) | 159,686 | 1,598,289 | 4,301 | median 428 | gender, English first language, age group, education (83% of workers) | toxicity -2..2 | CC0, figshare | yes, but incivility rather than hate, and 160k comments to graph |
| Wikipedia Personal Attacks / Aggression (2017) | 115,864 | 1,365,217 each | 4,053 | median 242 | same four fields | attack binary + types; aggression -3..3 | CC0 | yes, same caveats |
| DICES-350 / 990 (2023) | 350 / 990 | 43,050 / 72,103 | 123 / 173 | 350 (fully crossed) / about 417 | gender, locale, race, age group, education | chatbot safety, 24 sub-questions | CC BY 4.0 | yes for calibration; conversations, not posts |
| POPQUORN offensiveness (2023) | 1,500 | 13,036 | 262 | median 50 | gender, race, age, occupation, education | 1-5 offensiveness | GitHub, no license file | partly: small |
| HateXplain (2021) | 20,148 | 60,444 | 253 | median 41 | none | hate / offensive / normal + target + rationale | MIT | partly: ids come in fixed batch triples |
| Jigsaw Unintended Bias (2019) | about 1.8M (unverified) | unverified | about 8,900 (unverified) | unverified | none | toxicity + subtypes + identity mentions | CC0, Kaggle login | partly: no demographics |
| Unhealthy Comments Corpus (2020) | 48,909 | 227,975 | 588 | median 196 | none | 8 binaries incl. hostile | CC BY-NC-SA 4.0 | partly: incivility |
| Le-Wi-Di MD-Agreement (2023) | 10,753 | 53,765 | 819 | median 18 | none | binary offensive | GitHub, no license file | partly: thin per rater |
| Gab Hate Corpus (2022) | 27,665 | 86,529 | 18 | median 3,884 | attitudes (IAT, hate-crime beliefs) for 8 of 18 | hate + target groups + explicit/implicit | CC BY 4.0, OSF | partly: dense, too few raters for a demographic embedding |
| EDOS (2023) | 20,000 | 60,000 | 19 | median 3,979 | none | sexism | CC0 | partly |
| ToxiGen human annotations (2022) | about 9.3k | 27,450 | 43 | median 230 | age, gender, minority, politics, race | 1-5 harm, intent, in-group | custom license | partly: machine-generated text |
| Jigsaw Specialized Rater Pools (2022) | 25,500 | 382,500 | unverified | unverified | pool label only (African American / LGBTQ / control) | toxicity + subtypes | CC0, Kaggle | partly |
| ConvAbuse, HS-Brexit, ArMIS (Le-Wi-Di) | 4,050 / 1,120 / 943 | 12,168 / 6,720 / 2,829 | 8 / 6 / 3 | all or most items | group only (HS-Brexit, ArMIS) | abuse, hate, misogyny | GitHub | no for embeddings: too few raters |
| Kumar et al. (2021) | 107,620 | about 538k | 17,280 | about 20-31 | collected (schema unverified) | 5-pt toxicity | password from the author | partly: gated |
| Sap et al. Annotators with Attitudes (2022), EXIST 2023, VOICED, NLPositionality | | | | | | | request only, form, gated, or download down | no for now |

## Reading

- **Hosts for a second fit of the joint model, in order:** Social Bias Frames (closest to Latent Hatred's
  domain, politics among the demographics, a dense core of 77 workers), D3CODE (4,309 raters, moral foundations,
  4,554 items cheap to graph), CREHate (small, cross-cultural). Each needs its posts graphed with the v8 prompt;
  D3CODE and CREHate together are about 6,000 items.
- **Wikipedia Talk** has the most ratings per rater by far and demographics, but it is incivility, and 160k
  comments to graph.
- **Corpora with ids and no demographics** (HateXplain, Jigsaw, MD-Agreement, UCC) support rater embeddings
  learned only from ratings; a new rater there cannot be placed.
- **Where a corpus has neither ids nor per-rater labels**, as Latent Hatred, the joint model can still be used
  in one direction: the rater population learned elsewhere, integrated over, predicts its majority label, and the
  majority label constrains which mix of rater types is consistent with it (lh-type-pool.md showed it cannot
  identify the mix on its own).
