"""A lexicon distilled from the LLM's context notes, and the input augmentation that hands it to a small model.

Every v8 graph carries context notes, term and meaning, written for a reader outside the post's community
("illegals: undocumented immigrants; in this community the term often stands in for Hispanic people"). Collected
over the graphs of the posts a model trains on, they are a dictionary the LLM wrote. `build_lexicon` keeps the
terms that appear in enough posts and gives each its modal meaning; `Augmenter` appends the meanings of the
terms a text contains, rarest first, so the model reads the post with the notes a knowledgeable reader has.

The lexicon is built from training posts only: a test post's own note never reaches its augmented text.
"""

import json
import re
from pathlib import Path

import pandas as pd

GENERIC = re.compile(r"[\W\d_]+|date( context)?|context|url|via|rt|he|she|they|them|it|we|you|i|his|her|their|this|that|"
                     r"the|a|an|and|or|of|to|in|on|at|is|are|was|were|be|not|no|yes|so|if|but|with|for|from|by|as|"
                     r"who|what|when|where|why|how|all|some|one|two|post|tweet|hashtag|emoji|ellipsis|quote|link|retweet",
                     re.I)


def normalize_term(t: str) -> str:
    return t.lower().strip().strip("\"'.,;:!?()[]{}").strip()


def build_lexicon(notes: pd.DataFrame, allowed_ids, min_posts: int = 3, max_len: int = 40) -> pd.DataFrame:
    """term -> posts (distinct posts whose graph noted it among allowed_ids), meaning (the modal meaning, shortest on
    ties). Columns: term, posts, meaning."""
    N = notes[notes.id.isin(set(allowed_ids))].copy()
    N["t"] = N.term.map(normalize_term)
    N = N[(N.t.str.len() >= 2) & (N.t.str.len() <= max_len) & ~N.t.map(lambda s: bool(GENERIC.fullmatch(s)))]
    posts = N.groupby("t").id.nunique()
    keep = posts[posts >= min_posts].index
    N = N[N.t.isin(keep)]
    N["m"] = N.means.str.strip()
    rows = []
    for t, g in N.groupby("t"):
        counts = g.m.value_counts()
        top = counts[counts == counts.max()].index
        meaning = sorted(top, key=len)[0]
        rows.append({"term": t, "posts": int(posts[t]), "meaning": meaning})
    return pd.DataFrame(rows).sort_values("posts", ascending=False).reset_index(drop=True)


class Augmenter:
    """text -> text plus the notes for the lexicon terms it contains (whole-word match, case folded), rarest first,
    at most max_terms, each meaning cut at max_chars."""

    def __init__(self, lexicon: pd.DataFrame, max_terms: int = 3, max_chars: int = 100):
        self.meaning = dict(zip(lexicon.term, lexicon.meaning))
        self.posts = dict(zip(lexicon.term, lexicon.posts))
        self.max_terms, self.max_chars = max_terms, max_chars
        terms = sorted(self.meaning, key=len, reverse=True)
        self.pattern = re.compile(r"(?<![\w#@])(" + "|".join(map(re.escape, terms)) + r")(?![\w])", re.I) if terms else None

    def terms_in(self, text: str) -> list[str]:
        if self.pattern is None:
            return []
        found = {m.group(1).lower() for m in self.pattern.finditer(text)}
        return sorted(found, key=lambda t: (self.posts[t], t))[: self.max_terms]

    def __call__(self, text: str) -> str:
        terms = self.terms_in(text)
        if not terms:
            return text
        notes = "; ".join(f"{t}: {self.meaning[t][: self.max_chars].rstrip()}" for t in terms)
        return f"{text}\n[notes] {notes}"

    def save(self, path: Path):
        path.write_text(json.dumps({"max_terms": self.max_terms, "max_chars": self.max_chars,
                                    "terms": [{"term": t, "posts": self.posts[t], "meaning": m} for t, m in self.meaning.items()]}, indent=1))

    @classmethod
    def load(cls, path: Path) -> "Augmenter":
        d = json.loads(path.read_text())
        return cls(pd.DataFrame(d["terms"]), d["max_terms"], d["max_chars"])
