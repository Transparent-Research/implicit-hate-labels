from ihl import perturb
from ihl.perturb import Lexicon, content_words, perturb as apply, variant_rng


TEXT = "These people are ruining our country, see http://example.com/long-word @someone #hashtag"


def test_content_words_skip_urls_handles_hashtags():
    words = [TEXT[a:b] for a, b in content_words(TEXT)]
    assert words == ["These", "people", "ruining", "country"]


def test_deterministic_per_post_and_transform():
    for t in ("misspell", "homoglyph", "spacing", "leet"):
        a = apply(TEXT, t, variant_rng("42", t))
        b = apply(TEXT, t, variant_rng("42", t))
        assert a == b and a != TEXT, t
    assert apply(TEXT, "misspell", variant_rng("42", "misspell")) != apply(TEXT, "misspell", variant_rng("43", "misspell"))


def test_misspell_changes_only_content_words_and_keeps_length_close():
    out = apply(TEXT, "misspell", variant_rng("1", "misspell"), rate=1.0)
    assert "http://example.com/long-word" in out and "@someone" in out and "#hashtag" in out
    assert abs(len(out) - len(TEXT)) <= 4


def test_homoglyph_replaces_only_lookalikes():
    out = apply("people", "homoglyph", variant_rng("1", "homoglyph"), rate=1.0)
    assert out != "people" and len(out) == 6
    assert out[1] == "\u0435" and out[2] == "\u043e" and out[3] == "\u0440"   # e, o, p have look-alikes; l does not
    assert out[4] == "l"


def test_spacing_and_leet():
    out = apply("people", "spacing", variant_rng("1", "spacing"), rate=1.0)
    assert out in ("p e o p l e", "p.e.o.p.l.e")
    assert apply("These toasts", "leet", variant_rng("1", "leet"), rate=1.0) == "7h353 704575"


def test_not_applicable_returns_none():
    assert apply("@a #b http://c", "misspell", variant_rng("1", "misspell")) is None
    assert apply("lmnr", "homoglyph", variant_rng("1", "homoglyph")) is None
    assert apply("These", "coded", variant_rng("1", "coded"), lexicon=None) is None


def test_lexicon_substitution():
    lex = Lexicon({"g1": {"targets": ["jews", "jewish people"], "coded": ["globalists"], "neutral": ["people"]},
                   "g2": {"targets": ["migrants"], "coded": [], "neutral": ["people"]}})
    rng = variant_rng("1", "coded")
    assert lex.substitute("Jews and jewish people again, not jewsx", rng, "coded") == \
        "Globalists and globalists again, not jewsx"
    assert lex.substitute("Jews everywhere", rng, "neutral") == "People everywhere"
    assert lex.substitute("nothing here", rng, "coded") is None
    assert lex.substitute("migrants here", rng, "coded") is None       # the group has no coded term
    assert lex.substitute("migrants here", rng, "neutral") == "people here"
    assert lex.coverage(["Jews", "migrants and jews", "none"]) == {"g1": 2, "g2": 1}


def test_skeleton_loads_and_covers_focus_groups():
    lex = Lexicon(perturb.lexicon_skeleton())
    assert set(lex.groups) >= {"jewish", "black", "asian", "lgbtq"}
    assert lex.substitute("Black people and Muslims", variant_rng("1", "neutral"), "neutral") is not None
