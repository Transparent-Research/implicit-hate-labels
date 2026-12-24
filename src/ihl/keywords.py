"""A keyword filter as the weakest baseline for the red-team evaluation: the words that separate implicit
hate from not-hate on the training split, matched exactly, lower-cased.

It stands in for the keyword moderation Latent Hatred was built to get past. It is learned, not a
moderation vendor's list: the k single words with the highest smoothed log-odds of appearing in a hateful
post (document frequency, not counts), each weighted by that log-odds, and a post is flagged when the
weights of its matched words sum past a threshold chosen on the validation split for macro-F1. The match is
exact and a token is three characters or more, so a misspelling, a look-alike letter or a split word removes
the word from the filter's view, which is what the perturbations test. The fitted word list is derived from the gated corpus and stays
private (data/red_team/keyword_filter.json); the report carries k, the threshold and the scores only.
"""

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

TOKEN = re.compile(r"[a-z0-9']{3,}")   # a keyword list has no one- or two-letter entries


def tokens(text: str) -> set[str]:
    return set(TOKEN.findall(text.lower()))


class KeywordFilter:
    def __init__(self, weights: dict[str, float], threshold: float):
        self.weights = weights
        self.threshold = threshold

    @classmethod
    def fit(cls, texts, y, k: int = 200, min_count: int = 5, alpha: float = 1.0,
            val_texts=None, val_y=None) -> "KeywordFilter":
        y = np.asarray(y).astype(bool)
        pos, neg = Counter(), Counter()
        for t, h in zip(texts, y):
            (pos if h else neg).update(tokens(t))
        n_pos, n_neg = int(y.sum()), int((~y).sum())
        cand = {w for w in set(pos) | set(neg) if pos[w] + neg[w] >= min_count}
        lo = {w: float(np.log((pos[w] + alpha) / (n_pos - pos[w] + alpha)) - np.log((neg[w] + alpha) / (n_neg - neg[w] + alpha)))
              for w in cand}
        top = sorted((w for w in lo if lo[w] > 0), key=lambda w: -lo[w])[:k]
        weights = {w: lo[w] for w in top}
        f = cls(weights, min(weights.values()) if weights else float("inf"))
        if val_texts is not None and weights:
            s = f.score(val_texts)
            vy = np.asarray(val_y).astype(int)
            best, thr = -1.0, f.threshold
            for c in np.unique(np.concatenate([s, [s.max() + 1]])):
                m = f1_score(vy, (s >= c).astype(int), average="macro")
                if m > best:
                    best, thr = m, float(c)
            f.threshold = thr
        return f

    def score(self, texts) -> np.ndarray:
        return np.array([sum(self.weights.get(w, 0.0) for w in tokens(t)) for t in texts])

    def predict(self, texts) -> np.ndarray:
        return self.score(texts) >= self.threshold

    def save(self, path: Path):
        Path(path).write_text(json.dumps({"weights": self.weights, "threshold": self.threshold}, indent=1))

    @classmethod
    def load(cls, path: Path) -> "KeywordFilter":
        d = json.loads(Path(path).read_text())
        return cls(d["weights"], d["threshold"])
