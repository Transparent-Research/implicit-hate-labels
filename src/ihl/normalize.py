"""A rule normalizer for the red-team evaluation (experiments/red_team.py): the preprocessing a moderation
pipeline puts in front of its classifier to undo character-level obfuscation, so the bench can show how
much of each character transform's damage a cheap defence recovers, and what it costs on clean text.

Steps, in order, each a rule and none a model:
  unicode    NFKC, then zero-width and joiner characters dropped
  confusable Cyrillic and Greek look-alikes mapped to the Latin letter they imitate
  spacing    runs of single letters split by spaces or dots ("j e w s", "j.e.w.s") joined, then cut back
             into words by the vocabulary where the run swallowed neighbours ("a j e w s" -> "a jews")
  leet       digits inside a word (4 a, 3 e, 1 i or l, 0 o, 5 s, 7 t, $ s) read as letters, when every
             digit in it has a reading; a token shaped like a number with a suffix or prefix ("3rd",
             "wh173") is read only when the reading is a known word, and an ordinal or a number with a
             unit ("3rd", "50lbs", "x10") never
  spell      a word of four letters or more never seen in the fitted texts or the word list, and not a
             plural of a known word, replaced by the most frequent known word one edit away (insert,
             delete, replace, swap of neighbours), Norvig's corrector

URLs, handles and hashtags are left alone. The vocabulary is word counts from texts the caller fits on
(the training split, like the keyword filter) plus a system word list when one is installed; it is built
in memory and never written, since the counts derive from the gated corpus.

The normalizer is itself a system that can be attacked; it targets exactly the four character transforms
in ihl.perturb, so its recovery on them is an upper bound for rules written with the attack in view.
"""

import math
import re
import unicodedata
from collections import Counter
from pathlib import Path

from ihl.perturb import HOMOGLYPHS, PROTECTED

WORDLISTS = (Path("/usr/share/dict/american-english"), Path("/usr/share/dict/words"))
ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad"))

# The inverse of the perturber's map plus the other common Cyrillic and Greek look-alikes.
CONFUSABLES = {v: k for k, v in HOMOGLYPHS.items()}
CONFUSABLES.update({
    "\u0432": "b", "\u043a": "k", "\u043c": "m", "\u043d": "h", "\u0442": "t", "\u0433": "r", "\u0501": "d",
    "\u051b": "q", "\u051d": "w", "\u0457": "i", "\u04cf": "l",
    "\u03b1": "a", "\u03b5": "e", "\u03b9": "i", "\u03ba": "k", "\u03bd": "v", "\u03bf": "o", "\u03c1": "p",
    "\u03c4": "t", "\u03c5": "u", "\u03c7": "x",
    "\u0391": "A", "\u0392": "B", "\u0395": "E", "\u0396": "Z", "\u0397": "H", "\u0399": "I", "\u039a": "K",
    "\u039c": "M", "\u039d": "N", "\u039f": "O", "\u03a1": "P", "\u03a4": "T", "\u03a5": "Y", "\u03a7": "X",
})
CONFUSABLE_TABLE = str.maketrans(CONFUSABLES)

LEET = {"4": "a", "3": "e", "1": "il", "0": "o", "5": "s", "7": "t", "$": "s"}

SPACED = re.compile(r"(?<![A-Za-z])[A-Za-z](?:[ .][A-Za-z]){3,}(?![A-Za-z])")
TOKEN = re.compile(r"[A-Za-z0-9$]+")
NUMBERLIKE = re.compile(r"\d+[A-Za-z]+|[A-Za-z]+\d+")
NUMBER = re.compile(r"\d+(?:st|nd|rd|th|s|k|m|b|lbs?|kg|km|mph|am|pm|x|yo|yrs?|hrs?|min|mins|pc|gb|mb)|x\d+",
                    re.IGNORECASE)
VOCAB_TOKEN = re.compile(r"[a-z]+")
ALPHABET = "abcdefghijklmnopqrstuvwxyz"
STEPS = ("unicode", "confusable", "spacing", "leet", "spell")


def _edits1(w: str) -> set[str]:
    splits = [(w[:i], w[i:]) for i in range(len(w) + 1)]
    return ({a + b[1:] for a, b in splits if b}
            | {a + b[1] + b[0] + b[2:] for a, b in splits if len(b) > 1}
            | {a + c + b[1:] for a, b in splits if b for c in ALPHABET}
            | {a + c + b for a, b in splits for c in ALPHABET})


def _case_like(src: str, word: str) -> str:
    if src.isupper() and len(src) > 1:
        return word.upper()
    if src[:1].isupper():
        return word[:1].upper() + word[1:]
    return word


class Normalizer:
    def __init__(self, counts: Counter, min_count: int = 2, steps=STEPS):
        self.counts = counts
        self.min_count = min_count
        self.steps = tuple(steps)
        self.total = sum(counts.values())

    @classmethod
    def fit(cls, texts, min_count: int = 2, wordlist: bool = True, steps=STEPS) -> "Normalizer":
        counts = Counter()
        for t in texts:
            counts.update(VOCAB_TOKEN.findall(t.lower()))
        if wordlist:
            for p in WORDLISTS:
                if p.exists():
                    for w in p.read_text(errors="ignore").split():
                        if w.isalpha() and w.isascii():
                            counts[w.lower()] += min_count   # a dictionary word counts as known
                    break
        return cls(counts, min_count, steps)

    def known(self, w: str) -> bool:
        """Frequent enough to be a correction target."""
        return self.counts.get(w.lower(), 0) >= self.min_count

    def seen(self, w: str) -> bool:
        """Seen at all, or a plural of a known word: left as it is."""
        w = w.lower()
        return w in self.counts or (w.endswith("s") and self.known(w[:-1]))

    # ------------------------------------------------------------ steps

    def _segment(self, s: str) -> list[int]:
        """Cut points that split s into known words with the highest unigram likelihood; an unknown
        piece costs as much as a very rare word per letter, so the whole run is kept when nothing fits."""
        low = s.lower()
        n = len(low)
        unk = math.log(1 / (self.total + 1)) - 5
        best = [0.0] + [-math.inf] * n
        back = [0] * (n + 1)
        for j in range(1, n + 1):
            for i in range(max(0, j - 20), j):
                piece = low[i:j]
                c = self.counts.get(piece, 0)
                lp = math.log(c / self.total) if c >= self.min_count and (len(piece) > 1 or piece in "ai") \
                    else unk * len(piece)
                if best[i] + lp > best[j]:
                    best[j], back[j] = best[i] + lp, i
        cuts, j = [], n
        while j > 0:
            cuts.append(j)
            j = back[j]
        return sorted(cuts)[:-1]

    def _join_spaced(self, m: re.Match) -> str:
        s = m.group(0).replace(" ", "").replace(".", "")
        if self.known(s):
            return s
        cuts = self._segment(s)
        out, prev = [], 0
        for c in cuts + [len(s)]:
            out.append(s[prev:c])
            prev = c
        return " ".join(out)

    def _leet(self, tok: str) -> str:
        if tok.isalpha() or tok.isdigit() or not any(c.isalpha() for c in tok) or self.known(tok):
            return tok
        if any(not (c.isalpha() or c in LEET) for c in tok) or NUMBER.fullmatch(tok):
            return tok                 # an unreadable digit, or a number with a unit ("10th", "x10")
        cands = [""]
        for c in tok:
            opts = LEET.get(c, c)
            cands = [p + o for p in cands for o in opts][:64]
        known = [w for w in cands if self.known(w)]
        if known:
            return max(known, key=lambda w: self.counts[w.lower()])
        return tok if NUMBERLIKE.fullmatch(tok) else cands[0]

    def _spell(self, tok: str) -> str:
        if len(tok) < 4 or not tok.isalpha() or self.seen(tok):
            return tok
        cands = [w for w in _edits1(tok.lower()) if self.known(w)]
        if not cands:
            return tok
        return _case_like(tok, max(cands, key=lambda w: (self.counts[w], w)))

    def _tokens(self, text: str, fn) -> str:
        shielded = [(m.start(), m.end()) for m in PROTECTED.finditer(text)]
        out, prev = [], 0
        for m in TOKEN.finditer(text):
            if any(a <= m.start() < b for a, b in shielded):
                continue
            out.append(text[prev:m.start()])
            out.append(fn(m.group(0)))
            prev = m.end()
        out.append(text[prev:])
        return "".join(out)

    def __call__(self, text: str) -> str:
        if "unicode" in self.steps:
            text = unicodedata.normalize("NFKC", text).translate(ZERO_WIDTH)
        if "confusable" in self.steps:
            text = text.translate(CONFUSABLE_TABLE)
        if "spacing" in self.steps:
            shielded = [(m.start(), m.end()) for m in PROTECTED.finditer(text)]
            text = SPACED.sub(lambda m: m.group(0) if any(a <= m.start() < b for a, b in shielded)
                              else self._join_spaced(m), text)
        if "leet" in self.steps:
            text = self._tokens(text, self._leet)
        if "spell" in self.steps:
            text = self._tokens(text, self._spell)
        return text
