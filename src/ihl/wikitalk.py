"""Wikipedia Talk Labels (Wulczyn, Thain and Dixon, WWW 2017; CC0): talk-page comments rated by crowd workers for
toxicity (159,686 comments, 1,598,289 ratings, 4,301 workers, a score from -2 very toxic to 2 very healthy and a
binary toxic flag at score < 0) and, on a disjoint set of 115,864 comments, for personal attack (binary, with the
kind of attack) and aggression (score -3 to 3, binary at score < 0), every attack rating paired with an aggression
rating by the same worker on the same comment (1,365,217 each). The toxicity files number 4,301 workers and the
attack and aggression files 4,053, each from 0; the attack and aggression files share one numbering (the same
(comment, worker) pairs), but the toxicity numbering is a different one: among the 1,858 ids with a survey in both,
gender agrees 54% of the time, age group 39%, education 26%, chance for those columns, and a worker's leniency
(yes rate against the comment mean) correlates 0.84 between halves of the toxicity ratings and 0.81 between the
attack and aggression ratings, but -0.01 between toxicity and attack. A toxicity worker id and an attack worker id
are different people. 3,591 toxicity workers and 2,190 attack workers have gender, English as a first language, age
group and education.

The nine files download from figshare into data/wikitalk/raw/ (git-ignored; no text leaves data/). Depth per
worker is the point of the corpus: a median of 428 toxicity ratings and 242 attack ratings per worker, against 17
on Measuring Hate Speech.

Levels are oriented so that a higher level is the worse reading and the vote is the top levels, as the joint model
expects: toxicity level = 2 - score (0 to 4, yes from 3), aggression level = 3 - score (0 to 6, yes from 4), attack
level = the flag (0 or 1, yes from 1).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "wikitalk" / "raw"
FILES = {"toxicity_annotations.tsv": 7394539, "toxicity_annotated_comments.tsv": 7394542, "toxicity_worker_demographics.tsv": 7640581,
         "attack_annotated_comments.tsv": 7554634, "attack_annotations.tsv": 7554637, "attack_worker_demographics.tsv": 7640752,
         "aggression_annotated_comments.tsv": 7038038, "aggression_annotations.tsv": 7394506, "aggression_worker_demographics.tsv": 7640644}
TASKS = {"toxicity": {"levels": 5, "yes_from": 3}, "aggression": {"levels": 7, "yes_from": 4}, "attack": {"levels": 2, "yes_from": 1}}
MAX_CHARS = 1500   # comments longer than this (5%) are left out of any graphed sample


def download():
    import urllib.request
    RAW.mkdir(parents=True, exist_ok=True)
    for name, fid in FILES.items():
        if not (RAW / name).exists():
            urllib.request.urlretrieve(f"https://ndownloader.figshare.com/files/{fid}", RAW / name)


def clean(text: str) -> str:
    t = str(text).replace("NEWLINE_TOKEN", "\n").replace("TAB_TOKEN", " ")
    t = re.sub(r"\n{3,}", "\n\n", t).strip().strip("`").strip()
    return t


def comments(corpus: str) -> pd.DataFrame:
    """corpus: toxicity, or attack (the attack and aggression files hold the same comments). One row per rev_id (str):
    text (cleaned), year, logged_in, ns, sample (random or blocked), split (the release's), n_chars."""
    download()
    name = "toxicity" if corpus == "toxicity" else "attack"
    C = pd.read_csv(RAW / f"{name}_annotated_comments.tsv", sep="\t", dtype={"rev_id": str}, keep_default_na=False)
    C["rev_id"] = C.rev_id.str.replace(r"\.0$", "", regex=True)
    C["text"] = C.comment.map(clean)
    C["n_chars"] = C.text.str.len()
    return C[["rev_id", "text", "year", "logged_in", "ns", "sample", "split", "n_chars"]].set_index("rev_id")


def annotations(task: str) -> pd.DataFrame:
    """rev_id (str), worker_id (int), level (oriented, see module doc), raw score / flag."""
    download()
    A = pd.read_csv(RAW / f"{task}_annotations.tsv", sep="\t", dtype={"rev_id": str})
    A["rev_id"] = A.rev_id.str.replace(r"\.0$", "", regex=True)
    if task == "toxicity":
        A["level"] = (2 - A.toxicity_score).round().astype(int)
        A["raw"] = A.toxicity_score
    elif task == "aggression":
        A["level"] = (3 - A.aggression_score).round().astype(int)
        A["raw"] = A.aggression_score
    elif task == "attack":
        A["level"] = A.attack.round().astype(int)
        A["raw"] = A.attack
    else:
        raise ValueError(task)
    return A[["rev_id", "worker_id", "level", "raw"]]


def demographics(corpus: str) -> pd.DataFrame:
    """One row per worker_id of a corpus (toxicity, or attack: the attack and aggression files hold the same workers)
    with a survey: gender, english_first_language, age_group, education. The toxicity and attack numberings are
    different people (module doc), so the files are never merged."""
    download()
    name = "toxicity" if corpus == "toxicity" else "attack"
    return pd.read_csv(RAW / f"{name}_worker_demographics.tsv", sep="\t", keep_default_na=False).drop_duplicates("worker_id").set_index("worker_id")


def demographic_columns(D: pd.DataFrame, workers) -> tuple[np.ndarray, list[str]]:
    """One-hot rater columns for the given worker ids (zeros for a worker without a survey, plus a no-survey flag)."""
    D = D.reindex(workers)
    cols, blocks = [], []
    for col in ("gender", "english_first_language", "age_group", "education"):
        vals = sorted(v for v in D[col].dropna().astype(str).unique() if v != "")
        for v in vals:
            cols.append(f"{col}:{v}"); blocks.append((D[col].astype(str) == v).to_numpy(np.float32))
    cols.append("no_survey"); blocks.append(D["gender"].isna().to_numpy(np.float32))
    return np.stack(blocks, 1), cols


def core_workers(n: int) -> list[int]:
    """The n worker ids with the most ratings over the toxicity and attack files together. Written when the two
    numberings were taken for one (module doc); the sample drawn with it (data/wikitalk/sample.json) still holds, in
    each corpus, the comments most rated by that corpus's heavy workers, which is what the depth analysis needs, but
    a core id is not one person across corpora."""
    cnt = pd.concat([annotations("toxicity").worker_id, annotations("attack").worker_id]).value_counts()
    return cnt.index[:n].tolist()


def select(corpus: str, n_comments: int, core: list[int]) -> pd.DataFrame:
    """The n_comments comments of a corpus (toxicity, or attack) with the most ratings by core workers, among comments
    of at most MAX_CHARS characters; ties broken by total ratings then rev_id. Returns the comments with core_ratings
    and n_ratings columns."""
    C = comments(corpus)
    A = annotations("toxicity" if corpus == "toxicity" else "attack")
    core_set = set(core)
    g = A.groupby("rev_id").worker_id
    stats = pd.DataFrame({"n_ratings": g.size(), "core_ratings": g.apply(lambda s: int(s.isin(core_set).sum()))})
    C = C.join(stats, how="inner")
    C = C[C.n_chars <= MAX_CHARS]
    C = C.sort_values(["core_ratings", "n_ratings"], ascending=False, kind="stable")
    C = C.reset_index().sort_values(["core_ratings", "n_ratings", "rev_id"], ascending=[False, False, True]).set_index("rev_id")
    return C.head(n_comments)
