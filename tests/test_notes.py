import pandas as pd

from ihl.notes import Augmenter, build_lexicon


def test_lexicon_and_augmenter():
    notes = pd.DataFrame([
        {"id": "a", "term": "Illegals", "means": "Undocumented immigrants; stands in for Hispanic people."},
        {"id": "b", "term": "illegals", "means": "Undocumented immigrants, stands in for Hispanic people"},
        {"id": "c", "term": "illegals", "means": "Undocumented immigrants; stands in for Hispanic people."},
        {"id": "a", "term": "they", "means": "the group above"},
        {"id": "d", "term": "cuck", "means": "alt-right insult"},
        {"id": "z", "term": "zzz", "means": "only in a held-out post"},
    ])
    lex = build_lexicon(notes, allowed_ids={"a", "b", "c", "d"}, min_posts=3)
    assert lex.term.tolist() == ["illegals"]           # 'they' is generic, 'cuck' is in one post, 'zzz' is not allowed
    assert lex.meaning.iloc[0] == "Undocumented immigrants; stands in for Hispanic people."
    aug = Augmenter(lex)
    assert aug("Deport the illegals now") == "Deport the illegals now\n[notes] illegals: Undocumented immigrants; stands in for Hispanic people."
    assert aug("illegality is a word") == "illegality is a word"   # whole-word match only
    assert aug("#illegals") == "#illegals"                           # a hashtag is not a word match
