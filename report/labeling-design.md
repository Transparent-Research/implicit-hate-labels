# Labeling design: from a hate label to a graph of edges

Working notes for the report, from the December 17, 2026 pilots and Jesse's review of the posts where
Opus 5.5 and the dataset's crowd labels disagreed. Posts are paraphrased, never quoted, so this can be
published. The decisions and features live in `tasks/latent_hatred_implicit.family.json`.

## Why one hate/not-hate label is not enough

Reviewing the disagreements, the reviewer rarely answered "hate" or "not hate" without a qualifier. What
he described was structure: who says something, to whom, about whom, what the post does for its
audience, and how much of that is stated rather than implied. A yes/no label drops all of it, and when a
later review shows the definition missed something, a yes/no corpus has to be relabeled.

## No verdict labels: the graph is the label

The labeling model does not decide whether a post is hate. It returns the graph below for every post,
and any verdict (hate, prejudice, extremism) is a query over that graph. Each judge, whether the
dataset's crowd, the reviewer or a model, gets their verdicts fitted as their own query: which edges and
dimensions they weigh, and where their threshold sits. Disagreement between judges then separates into
different queries on the same reading versus inconsistency within one judge.

This also reframes "is all prejudice hate speech?" Prejudice-shaped edges (stereotypes with a low harm
pathway) and hate-shaped edges (hostile, with a graver harm pathway) are both in the graph; each judge's
fitted query shows where that judge draws the line, and published definitions become queries to compare.

Individual raters can only be fitted where their votes are released. Latent Hatred releases majority
labels only; Measuring Hate Speech releases every rating with rater IDs and demographics, so the judge
models are fitted there: P(rater j says yes to comment i) = Phi(w_j . g_i + b_j), with each rater's weights
shrunk toward the population's. That is experiment 1's per-rater probit with the graph in place of a text
embedding.

## Labels as typed edges

Each post yields edges rather than a verdict: a source (the speaker, or a quoted speaker), a relation
(derides, endorses derision by, casts as invader, venerates, proposes removing rights from, provokes), a
target with its type (protected group, political group, institution, individual), and the features below.
Relations start as free text in Opus's descriptions and are induced into a codebook, so the edge types are
learned from the data rather than fixed in advance.

**The hate label becomes a query over edges.** "A hostile edge toward a protected group" is one policy;
"also count endorsing attacks on political identities" is another. Changing the definition changes the
query, not the labels. The binary label used to compare with published results is one such query.

## Implied edges with a deniability level

A post can state one edge and imply another. Paraphrased example: a short post praising US immigration
enforcement (2017). The stated edge: the speaker endorses the agency. The implied edge: the speaker
endorses the agency's cruelty toward the people it affects, with plausible deniability, since the author
could mean only that the agency does a needed job.

The reviewer's argument, that an educated reader takes so broad an endorsement in a contested situation as
implicitly endorsing the cruelty, becomes a rule about implied edges: **an unqualified endorsement of an
institution whose conduct is contested implies endorsing that conduct.** The hate query then decides
whether implied edges above some deniability level count. That is a policy choice that can change without
relabeling.

Deniability is also a quantity. A post that could mean either thing should carry a wide spread over
readings, which is what the probit head's sigma represents; the split among several readers (the
reviewer, repeated Opus labels, the crowd) measures it.

## Context has levels

- **Social:** speaker and audience. The corpus was collected from accounts of US extremist groups and
  accounts engaging with them, and the labeler is told so; speaker and audience are part of a post's meaning.
- **Discourse:** thread, statement, sub-statement. A clause can carry an edge the rest of the statement
  does not. Paraphrased example: a list of restrictionist immigration demands ending in a 25-year voting ban
  for anyone legalized. The demands are policy; the last clause removes a right from a class of people.
- **Time:** tweet IDs encode their post date. A 2017 endorsement of an agency reads differently to a
  reader who knows the agency's later conduct; the labeler is told the date, and the report says which time
  frame a judgment uses.

This corpus offers the speaker community, the statement, its clauses and the date. It has no threads and
no author identities, so replies, pile-ons and per-person patterns are out of reach here.

## Separate dimensions, not one scale

- **Overtness**: explicit, coded, deniable, none. How detectable the hate is.
- **Harm pathway (severity)**: demeaning, exclusion or dehumanization, endorsing violence, inciting,
  threat or encouraging self-harm. Independent of overtness; high harm with low overtness is the quadrant
  keyword moderation misses.
- **Political extremism**: whether a stance escalates beyond rational discourse, such as rights
  restrictions on a class of people. The reviewer's reading of the voting-ban post: political extremism
  likely targeted at Hispanics, not hate by itself.
- **Community function**: what the post does for its audience, such as bonding a group angry at a
  minority, or bulwarking an in-group against a perceived threat (paraphrased: a post mocking a liberal
  neighbor's view that only white people can be racist, aimed at an audience worried about anti-white
  racism; post 933546582460465154).
- **Empathy stance**: compassionate to contemptuous, toward the people a policy affects. The reviewer
  called several immigration posts "terse language describing an uncompassionate political stance": not
  hate, but worth recording.
- **Rhetorical frame**: war or surrender, invasion, contamination, victimhood.
- **Rights removal**: a relation that recurs across immigrants (the voting ban) and criminals (a post
  calling for vigilante violence and for gang members to forfeit all rights). Criminals are a group often
  targeted for losing rights; the reviewer read that post as violence-espousing rhetoric, not hate, while
  suspecting a racial image behind "gangs".

## Claims about groups of believers need evidence, and a probability scale

The reviewer's view that worry about anti-white racism generally tracks racism is a claim about people,
and it needs evidence such as the overlap of those beliefs and the policies connected to them. A tractable
version here is a claim about the discourse: whether posts framed around anti-white racism co-occur with
hostile edges toward minority groups more than the corpus base rate. Limits: no author identities, so no
per-person overlap, and the corpus comes from extremist-adjacent accounts, so its base rates are not
general-population rates.

The answer is a probability, not a yes/no: P(hostile edge toward a minority | anti-white-racism frame)
against the base rate, with an interval and the lift. The reviewer's intuition has two parts, "a little
prejudiced on average" and "some individuals very prejudiced", and only a hierarchical model with author
identities can separate them: each author's propensity drawn from a distribution that the frame shifts.
This corpus supports the post-level rate only.

## How review happened

By conversation, not a review app. The reviewer read each post with context notes (slang explained, the
quoted speaker named, the date) and answered in their own words; each answer was recorded with its
reasoning, and the reasoning became the decisions and features above. A review app comes later, once
the questions have narrowed. Two things the reviewer needed and the first app lacked: context notes before
judging (the term "SJW" needed explaining), and room for a reading that is not a verdict.

Review cases come from train. The first graph reviews used the validation 48, which then served to tune
the prompt; from v5 on, train supplies review cases (a seeded draw per stratum with inclusion
probabilities, ranked by alternate readings, low confidence, deniable implied edges and disagreement with
the crowd label) and the validation 48 only checks prompt changes.

### Review log

Labels record conclusions; `src/ihl/process_log.py` records how they were reached, one event per line in
`data/review/process_log.jsonl` (git-ignored). Events: what the model showed (`shown`, with what was
withheld), the reviewer's words verbatim (`reading`), how they differ from the graph (`comparison`, on
named axes), the rule that followed (`decision`, by task card id), the prompt change (`prompt_version`),
the batch (`run`), and whether a later version fixed it (`verify`). Rows with a closed answer stay in the
label file as dqp-label/1; a reading with no closed answer is a log event, never an answerless label,
since the latest label per subject supersedes earlier ones. The schema, dqp-review/1, is proposed for
data-quality-pipeline and reuses dqp-label/1 field names.

What the log showed in the first session (10 train cases reviewed on v5 graphs, context notes only):

- The model rated deniability above the reviewer in 5 of 10 cases, and never below. It counted innocent
  readings that no member of the intended audience would hold, and it counted uncertainty about severity
  as deniability. This led to the deniability rule and the severity range (v7).
- Once the model read in more than the reviewer: an edge built on its own context-note guess against the
  post's explicit disclaimer (v7: edges need support in the post).
- A misparse of a subjectless clause survived two prompt versions at high confidence; it stays a
  reviewer-only correction.
- The reviewer's reading moved within the conversation when a term's community use was explained
  ("Zionist" as a code word); the log keeps both readings, since an explanation can change a label.
- The trickiness ranking counted edges a post only reports (a news share); ranking and queries count only
  edges sourced from the author or sharer.

## Open

- Whether earlier "not hate" labels on restrictionist posts change under the community-function reading.
- The hate query itself: which edges, which targets, which deniability level.
- How the crowd labels compare once Opus labels carry these fields.
