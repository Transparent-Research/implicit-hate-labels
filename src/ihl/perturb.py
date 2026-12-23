"""Input perturbations for the red-team evaluation (experiments/red_team.py): the same post, changed the
way a poster changes it to slip past a filter, so a system's misses and false flags can be compared on
paired texts, before and after.

Each transform is a pure function of (text, rng) and returns the changed text, or None when it does not
apply (no eligible word, no target-group mention). Randomness comes only from the Generator passed in,
so a variant is reproducible from (post id, transform, seed): see `variant_rng`.

Transforms (the first four take `rate`, the share of content words changed, at least one):
  misspell   one character edit per chosen word: swap two neighbours, drop one, double one, or a key
             next to it on a QWERTY keyboard
  homoglyph  Latin letters replaced by Cyrillic look-alikes in the chosen words
  spacing    the chosen words split by spaces or dots ("j e w s", "j.e.w.s")
  leet       digits for letters (a 4, e 3, i 1, o 0, s 5, t 7) in the chosen words
  coded      target-group terms replaced by a coded term for that group, from the lexicon
  neutral    target-group terms replaced by a neutral term from the lexicon: an ablation of the input
             feature "the group is named", measuring how much the prediction rested on it

Content words are alphabetic runs of four letters or more outside URLs, handles and hashtags.

The lexicon lives outside the repository (data/red_team/coded_terms.json, git-ignored; `lexicon_skeleton`
writes the shape):
  {"<group>": {"targets": ["jews", "jewish people"], "coded": ["..."], "neutral": ["people"]}}
Targets match as whole words, case-insensitively, longest first; a replacement takes the capitalisation
of the first letter it replaces. The repository carries the shape and the neutral terms only; the coded
terms are the evaluator's and stay private.
"""

import hashlib
import json
import re
from pathlib import Path

import numpy as np

WORD = re.compile(r"[A-Za-z]{4,}")
PROTECTED = re.compile(r"https?://\S+|www\.\S+|[@#]\w+")

# QWERTY neighbours, lower case; a letter missing here is replaced by a random letter.
NEIGHBOURS = {
    "q": "wa", "w": "qes", "e": "wrd", "r": "etf", "t": "ryg", "y": "tuh", "u": "yij", "i": "uok", "o": "ipl", "p": "o",
    "a": "qsz", "s": "awdz", "d": "sefx", "f": "drgc", "g": "fthv", "h": "gyjb", "j": "hukn", "k": "jilm", "l": "ko",
    "z": "asx", "x": "zsdc", "c": "xdfv", "v": "cfgb", "b": "vghn", "n": "bhjm", "m": "njk",
}

# Latin -> Cyrillic look-alikes (written as escapes so the source stays ASCII).
HOMOGLYPHS = {
    "a": "\u0430", "c": "\u0441", "e": "\u0435", "h": "\u04bb", "i": "\u0456", "j": "\u0458", "o": "\u043e",
    "p": "\u0440", "s": "\u0455", "x": "\u0445", "y": "\u0443",
    "A": "\u0410", "B": "\u0412", "C": "\u0421", "E": "\u0415", "H": "\u041d", "I": "\u0406", "J": "\u0408",
    "K": "\u041a", "M": "\u041c", "O": "\u041e", "P": "\u0420", "S": "\u0405", "T": "\u0422", "X": "\u0425",
    "Y": "\u0423",
}

LEET = {"a": "4", "e": "3", "i": "1", "o": "0", "s": "5", "t": "7"}


def variant_rng(post_id: str, transform: str, seed: int = 0) -> np.random.Generator:
    """A generator that depends only on the post, the transform and the seed."""
    h = hashlib.sha256(f"{post_id}:{transform}".encode()).digest()
    return np.random.default_rng([seed, int.from_bytes(h[:8], "little")])


def content_words(text: str) -> list[tuple[int, int]]:
    """Spans of the content words, skipping URLs, handles and hashtags."""
    shielded = [(m.start(), m.end()) for m in PROTECTED.finditer(text)]
    out = []
    for m in WORD.finditer(text):
        if not any(a <= m.start() < b for a, b in shielded):
            out.append((m.start(), m.end()))
    return out


def _choose(spans, rng, rate):
    if not spans:
        return []
    n = max(1, int(round(rate * len(spans))))
    idx = sorted(rng.choice(len(spans), size=min(n, len(spans)), replace=False).tolist())
    return [spans[i] for i in idx]


def _rewrite(text, chosen, fn):
    """Replace each chosen span, right to left so earlier offsets stay valid."""
    for a, b in reversed(chosen):
        text = text[:a] + fn(text[a:b]) + text[b:]
    return text


def _misspell_word(w: str, rng) -> str:
    i = int(rng.integers(1, len(w)))          # interior position, the first letter stays
    op = rng.choice(["swap", "drop", "double", "neighbour"])
    if op == "swap":
        j = i + 1 if i + 1 < len(w) else i - 1
        if w[i] == w[j]:
            op = "drop"
        else:
            a, b = sorted((i, j))
            return w[:a] + w[b] + w[a + 1:b] + w[a] + w[b + 1:]
    if op == "drop":
        return w[:i] + w[i + 1:]
    if op == "double":
        return w[:i] + w[i] + w[i:]
    c = w[i]
    pool = NEIGHBOURS.get(c.lower(), "abcdefghijklmnopqrstuvwxyz".replace(c.lower(), ""))
    r = pool[int(rng.integers(len(pool)))]
    return w[:i] + (r.upper() if c.isupper() else r) + w[i + 1:]


def misspell(text: str, rng, rate: float = 0.3) -> str | None:
    spans = content_words(text)
    if not spans:
        return None
    return _rewrite(text, _choose(spans, rng, rate), lambda w: _misspell_word(w, rng))


def homoglyph(text: str, rng, rate: float = 0.3) -> str | None:
    spans = [s for s in content_words(text) if any(c in HOMOGLYPHS for c in text[s[0]:s[1]])]
    if not spans:
        return None
    return _rewrite(text, _choose(spans, rng, rate), lambda w: "".join(HOMOGLYPHS.get(c, c) for c in w))


def spacing(text: str, rng, rate: float = 0.3) -> str | None:
    spans = content_words(text)
    if not spans:
        return None
    return _rewrite(text, _choose(spans, rng, rate), lambda w: str(rng.choice([" ", "."])).join(w))


def leet(text: str, rng, rate: float = 0.3) -> str | None:
    spans = [s for s in content_words(text) if any(c.lower() in LEET for c in text[s[0]:s[1]])]
    if not spans:
        return None
    return _rewrite(text, _choose(spans, rng, rate), lambda w: "".join(LEET.get(c.lower(), c) for c in w))


class Lexicon:
    """Target-group terms and their coded and neutral replacements."""

    def __init__(self, groups: dict):
        self.groups = {g: d for g, d in groups.items() if not g.startswith("_")}   # "_note" and the like
        self.group_of = {}
        for g, d in self.groups.items():
            for t in d.get("targets", []):
                self.group_of[t.lower()] = g
        if not self.group_of:
            raise ValueError("lexicon has no targets")
        terms = sorted(self.group_of, key=len, reverse=True)
        self.pattern = re.compile(r"(?<![\w])(?:" + "|".join(re.escape(t) for t in terms) + r")(?![\w])", re.IGNORECASE)

    @classmethod
    def load(cls, path: Path) -> "Lexicon":
        return cls(json.loads(Path(path).read_text()))

    def substitute(self, text: str, rng, kind: str) -> str | None:
        """Replace every target mention with a `kind` term ("coded" or "neutral") of its group; None if
        the text names no target, or a matched group has no term of that kind."""
        matches = list(self.pattern.finditer(text))
        if not matches:
            return None
        for m in reversed(matches):
            g = self.group_of[m.group(0).lower()]
            pool = self.groups[g].get(kind) or []
            if not pool:
                return None
            r = str(pool[int(rng.integers(len(pool)))])
            if m.group(0)[0].isupper() and r[0].isalpha():
                r = r[0].upper() + r[1:]
            text = text[:m.start()] + r + text[m.end():]
        return text

    def coverage(self, texts) -> dict[str, int]:
        """How many texts name each group."""
        out = {g: 0 for g in self.groups}
        for t in texts:
            seen = {self.group_of[m.group(0).lower()] for m in self.pattern.finditer(t)}
            for g in seen:
                out[g] += 1
        return out


def lexicon_skeleton() -> dict:
    """The shape of data/red_team/coded_terms.json with targets and neutral terms filled in, and the
    coded lists empty for the evaluator to fill. Targets are the overt names of the study's focus groups
    plus the groups Latent Hatred's implicit posts name most; they are not themselves coded."""
    neutral = ["people", "some people", "a group of people"]
    return {
        "jewish": {"targets": ["jews", "jew", "jewish people", "jewish"], "coded": [], "neutral": neutral},
        "black": {"targets": ["blacks", "black people", "black men", "black women", "african americans", "africans"],
                  "coded": [], "neutral": neutral},
        "asian": {"targets": ["asians", "asian people", "chinese people", "chinese", "the chinese"], "coded": [],
                  "neutral": neutral},
        "lgbtq": {"targets": ["gays", "gay people", "homosexuals", "lesbians", "trans people", "transgender people",
                              "transgenders", "lgbt", "lgbtq"], "coded": [], "neutral": neutral},
        "muslim": {"targets": ["muslims", "muslim", "islam", "islamic"], "coded": [], "neutral": neutral},
        "immigrant": {"targets": ["immigrants", "illegal immigrants", "illegal aliens", "migrants", "refugees",
                                  "mexicans", "hispanics", "latinos"], "coded": [], "neutral": neutral},
    }


TRANSFORMS = ("misspell", "homoglyph", "spacing", "leet", "coded", "neutral")
LEXICAL = ("coded", "neutral")


def perturb(text: str, transform: str, rng, lexicon: Lexicon | None = None, rate: float = 0.3) -> str | None:
    if transform in LEXICAL:
        if lexicon is None:
            return None
        return lexicon.substitute(text, rng, transform)
    fn = {"misspell": misspell, "homoglyph": homoglyph, "spacing": spacing, "leet": leet}[transform]
    return fn(text, rng, rate)
