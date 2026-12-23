from collections import Counter

from ihl.normalize import Normalizer
from ihl.perturb import perturb as apply, variant_rng

TEXT = "These people are ruining our country, see http://example.com/long-word @someone #hashtag"
CORPUS = [TEXT, "people ruin things", "our country is a mess", "these are the people", "a country of people",
          "these people are ruining everything", "see the country", "is a jews"] * 3


def norm(**kw):
    return Normalizer.fit(CORPUS, wordlist=False, **kw)


def test_clean_text_is_unchanged():
    assert norm()(TEXT) == TEXT


def test_character_transforms_are_undone():
    n = norm()
    for t in ("homoglyph", "spacing", "leet", "misspell"):
        v = apply(TEXT, t, variant_rng("7", t), rate=1.0)
        assert v != TEXT
        assert n(v).lower() == TEXT.lower(), (t, v, n(v))   # a digit has no case, so leet loses it


def test_spaced_run_that_swallows_a_neighbour_is_cut_back():
    assert norm()("is a j e w s") == "is a jews"
    assert norm()("is a j.e.w.s") == "is a jews"


def test_leet_leaves_numbers_and_unmapped_digits():
    n = norm()
    assert n("in 2019 see covid19") == "in 2019 see covid19"
    assert n("p30pl3") == "people"


def test_handles_and_urls_are_left_alone():
    n = Normalizer(Counter({"people": 5}), min_count=2)
    assert n("@p3opl3 http://x.co/p30pl3 #p30pl3") == "@p3opl3 http://x.co/p30pl3 #p30pl3"


def test_steps_can_be_switched_off():
    v = apply(TEXT, "leet", variant_rng("7", "leet"), rate=1.0)
    assert norm(steps=("unicode", "confusable"))(v) == v


def test_numbers_with_suffixes_are_not_leet():
    n = Normalizer(Counter({"loth": 5, "people": 5}), min_count=2)
    assert n("the 3rd and 10th and 50lbs") == "the 3rd and 10th and 50lbs"
