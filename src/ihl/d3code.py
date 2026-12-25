"""D3CODE (Davani, Diaz, Baker and Prabhakaran, FAccT 2024; CC BY 4.0): 4,554 Jigsaw comments rated for
offensiveness 0-4 by 4,309 raters from 21 countries in eight regions, 35 ratings per rater, a median of 24
raters per item; each rater with age band, gender, region, country, self-reported socio-economic status (1-10)
and six moral-foundation scores (care, equality, proportionality, authority, loyalty, purity).

The files are downloaded from github.com/google-research-datasets/D3code (dataset/) into data/d3code/raw/
(git-ignored); no text leaves data/. A rating of -1 means the rater did not understand the comment and is kept
apart from the scale. 34 item ids appear more than once in the items file (4,590 rows), with the same text under
several sampling strata; one row is kept per id with its strata joined.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "d3code" / "raw"
URL = "https://raw.githubusercontent.com/google-research-datasets/D3code/main/dataset/"
MORAL = ("care", "equality", "proportionality", "authority", "loyalty", "purity")


def download():
    import urllib.request
    RAW.mkdir(parents=True, exist_ok=True)
    for f in ("d3-items.csv", "d3-raters.csv", "d3-ratings.csv"):
        if not (RAW / f).exists():
            urllib.request.urlretrieve(URL + f, RAW / f)


def items() -> pd.DataFrame:
    """One row per item: item_id (str), text, category and sub-category (joined with | when listed twice)."""
    download()
    I = pd.read_csv(RAW / "d3-items.csv")
    I = I.rename(columns={"sub-category": "subcategory"})
    out = I.groupby("item_id").agg(text=("text", "first"), category=("category", lambda s: "|".join(sorted(set(s)))),
                                   subcategory=("subcategory", lambda s: "|".join(sorted(set(s))))).reset_index()
    out["item_id"] = out.item_id.astype(str)
    return out


def raters() -> pd.DataFrame:
    download()
    return pd.read_csv(RAW / "d3-raters.csv")


def ratings() -> pd.DataFrame:
    """item_id (str), rater_id, rating (0-4, or -1 for not understood)."""
    download()
    X = pd.read_csv(RAW / "d3-ratings.csv")
    return pd.DataFrame({"item_id": X.item_id.astype(str), "rater_id": X.rater_id, "rating": X.rating_raw.astype(int)})
