"""Latent Hatred (ElSherief et al., EMNLP 2021; CC-BY-4.0, distributed after a survey) for the binary task.

The repository never contains the corpus: set LATENT_HATRED_DIR (in .env or the environment) to the
unpacked `implicit-hate-corpus` folder. The release has only each post's stage-1 class, not the three
workers' votes.

Binary task as in the paper: implicit_hate (1) against not_hate (0), explicit_hate left out; 60/20/20
splits stratified by class, one per seed.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def corpus_dir() -> Path:
    d = os.environ.get("LATENT_HATRED_DIR")
    if not d and (ROOT / ".env").exists():
        for line in (ROOT / ".env").read_text().splitlines():
            if line.startswith("LATENT_HATRED_DIR="):
                d = line.split("=", 1)[1].strip()
    if not d:
        raise SystemExit("set LATENT_HATRED_DIR to the unpacked implicit-hate-corpus folder (see .env.example)")
    return Path(d).expanduser()


def load_binary() -> pd.DataFrame:
    """id, post, y (1 = implicit hate), for the implicit/not-hate posts. The posts file has no ID column;
    its rows align with implicit_hate_v1_stg1.tsv, which is checked through the class column."""
    d = corpus_dir()
    ids = pd.read_csv(d / "implicit_hate_v1_stg1.tsv", sep="\t", dtype=str)
    posts = pd.read_csv(d / "implicit_hate_v1_stg1_posts.tsv", sep="\t", dtype=str)
    if len(ids) != len(posts) or not (ids["class"].values == posts["class"].values).all():
        raise ValueError("stage-1 ID and post files do not align")
    df = pd.DataFrame({"id": ids.ID, "post": posts.post, "cls": ids["class"]})
    df = df[df.cls.isin(["implicit_hate", "not_hate"])].reset_index(drop=True)
    df["y"] = (df.cls == "implicit_hate").astype(int)
    return df.drop(columns="cls")


def load_explicit() -> pd.DataFrame:
    """id, post for the explicit_hate posts, which the binary task leaves out."""
    d = corpus_dir()
    ids = pd.read_csv(d / "implicit_hate_v1_stg1.tsv", sep="\t", dtype=str)
    posts = pd.read_csv(d / "implicit_hate_v1_stg1_posts.tsv", sep="\t", dtype=str)
    if len(ids) != len(posts) or not (ids["class"].values == posts["class"].values).all():
        raise ValueError("stage-1 ID and post files do not align")
    df = pd.DataFrame({"id": ids.ID, "post": posts.post, "cls": ids["class"]})
    return df[df.cls == "explicit_hate"].drop(columns="cls").reset_index(drop=True)


def load_stage2() -> pd.Series:
    """Stage-2 implicit class (white_grievance, incitement, ..., irony, other) by post ID, for implicit posts."""
    s2 = pd.read_csv(corpus_dir() / "implicit_hate_v1_stg2.tsv", sep="\t", dtype=str)
    return s2.set_index("ID").implicit_class


def split(y: np.ndarray, seed: int, frac=(0.6, 0.2, 0.2)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stratified train/val/test indices."""
    rng = np.random.default_rng(seed)
    parts = ([], [], [])
    for cls in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == cls))
        a, b = int(frac[0] * len(idx)), int((frac[0] + frac[1]) * len(idx))
        for p, s in zip(parts, (idx[:a], idx[a:b], idx[b:])):
            p.append(s)
    return tuple(rng.permutation(np.concatenate(p)) for p in parts)
