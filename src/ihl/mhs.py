"""Measuring Hate Speech (Kennedy et al., 2020; CC-BY-4.0) as per-comment vote counts.

The `hatespeech` item is the survey question "Is this comment hate speech?" coded 0 = no, 1 = unclear,
2 = yes. A comment becomes k "yes" votes out of m raters. Two codings of the middle answer:

    "unclear_is_no"  (main)        k = #yes, m = all raters
    "unclear_dropped" (sensitivity) k = #yes, m = raters who answered yes or no

Text is returned for embedding only; nothing downstream writes it out.
"""

import numpy as np
import pandas as pd

DATASET = "ucberkeley-dlab/measuring-hate-speech"

# AddressHate's four focus areas -> the dataset's target columns
FOCUS_GROUPS = {
    "anti-Black": "target_race_black",
    "antisemitic": "target_religion_jewish",
    "anti-Asian": "target_race_asian",
    "anti-gay": "target_sexuality_gay",
}

CODINGS = ("unclear_is_no", "unclear_dropped")

# The linking comments were rated by every rater cohort (243-815 raters each); the rest have 1 to 3 or so.
LINKING_MIN_RATERS = 10


def load_ratings() -> pd.DataFrame:
    from datasets import load_dataset

    return load_dataset(DATASET, split="train").to_pandas()


def comments(ratings: pd.DataFrame) -> pd.DataFrame:
    """One row per comment, sorted by comment_id: text, vote counts under both codings, and a focus-group
    flag set when more than half the comment's raters tagged that target."""
    g = ratings.groupby("comment_id")
    out = pd.DataFrame({
        "text": g.text.first(),
        "k": g.hatespeech.apply(lambda s: int((s == 2).sum())),
        "m": g.size(),
        "n_unclear": g.hatespeech.apply(lambda s: int((s == 1).sum())),
    })
    out["m_dropped"] = out.m - out.n_unclear
    for name, col in FOCUS_GROUPS.items():
        out[name] = g[col].mean() > 0.5
    return out.sort_index()


def votes(c: pd.DataFrame, coding: str) -> tuple[np.ndarray, np.ndarray]:
    if coding == "unclear_is_no":
        return c.k.to_numpy(float), c.m.to_numpy(float)
    if coding == "unclear_dropped":
        return c.k.to_numpy(float), c.m_dropped.to_numpy(float)
    raise ValueError(coding)


def split(n: int, seed: int, frac=(0.7, 0.1, 0.2)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train/val/test indices over comments, so a comment's ratings never straddle splits."""
    perm = np.random.default_rng(seed).permutation(n)
    a, b = int(frac[0] * n), int((frac[0] + frac[1]) * n)
    return perm[:a], perm[a:b], perm[b:]
