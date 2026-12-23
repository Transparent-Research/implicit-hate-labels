import numpy as np

from ihl.keywords import KeywordFilter, tokens


def test_tokens_lowercase_and_exact():
    assert tokens("They're Coming, again! a is") == {"they're", "coming", "again"}
    assert "coming" not in tokens("c o m i n g") and "coming" not in tokens("c\u043eming")   # split, Cyrillic o


def test_fit_picks_hateful_words_and_val_threshold():
    hate = [f"the invaders are coming {i}" for i in range(20)]
    fine = [f"the garden is lovely {i}" for i in range(20)]
    texts, y = hate + fine, [1] * 20 + [0] * 20
    f = KeywordFilter.fit(texts, y, k=3, min_count=3, val_texts=texts, val_y=y)
    assert set(f.weights) == {"invaders", "are", "coming"}
    assert f.predict(["invaders are coming"]).all() and not f.predict(["a lovely garden"]).any()
    assert f.predict(["1nvaders are c0ming"]).sum() == 0 or f.score(["1nvaders are c0ming"])[0] < f.score(["invaders are coming"])[0]


def test_save_load_roundtrip(tmp_path):
    f = KeywordFilter({"abc": 1.5}, 1.0)
    f.save(tmp_path / "k.json")
    g = KeywordFilter.load(tmp_path / "k.json")
    assert g.weights == {"abc": 1.5} and g.threshold == 1.0
    assert np.array_equal(g.score(["abc def", "def"]), [1.5, 0.0])
