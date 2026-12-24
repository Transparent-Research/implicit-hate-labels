"""The guarded writer of variant texts: a vid whose text changes must not keep graphs made from the old text."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import red_team  # noqa: E402


def _setup(tmp_path, monkeypatch):
    monkeypatch.setattr(red_team, "DATA", tmp_path)
    rows = [{"vid": "p1", "id": "p1", "transform": "original", "text": "a post"},
            {"vid": "p1__leet", "id": "p1", "transform": "leet", "text": "a p0st"},
            {"vid": "p1__spacing", "id": "p1", "transform": "spacing", "text": "a p o s t"}]
    red_team.write_texts(tmp_path / "s_variants.jsonl", rows, "s")
    (tmp_path / "s_graphs").mkdir()
    (tmp_path / "s_recover").mkdir()
    for name in ("p1__leet.json", "p1__leet~norm.json", "p1__spacing.json"):
        (tmp_path / "s_graphs" / name).write_text("{}")
    (tmp_path / "s_recover" / "p1__leet.json").write_text("{}")
    (tmp_path / "s_adaptive_finetune.jsonl").write_text(
        json.dumps({"vid": "p1__leet_adv_finetune", "id": "p1", "transform": "leet_adv_finetune", "text": "a p0st", "pick": "0"}) + "\n"
        + json.dumps({"vid": "p1__spacing_adv_finetune", "id": "p1", "transform": "spacing_adv_finetune", "text": "a.p.o.s.t", "pick": "3"}) + "\n")
    (tmp_path / "s_graphs" / "p1__leet_adv_finetune~norm.json").write_text("{}")
    return rows


def test_same_texts_rewrite_freely(tmp_path, monkeypatch):
    rows = _setup(tmp_path, monkeypatch)
    red_team.write_texts(tmp_path / "s_variants.jsonl", rows, "s")
    assert len(list((tmp_path / "s_graphs").glob("*.json"))) == 4


def test_changed_text_with_graphs_is_refused_without_force(tmp_path, monkeypatch):
    rows = _setup(tmp_path, monkeypatch)
    rows[1]["text"] = "a p05t"
    with pytest.raises(SystemExit, match="1 texts would change"):
        red_team.write_texts(tmp_path / "s_variants.jsonl", rows, "s")
    assert (tmp_path / "s_graphs" / "p1__leet.json").exists()
    assert json.loads((tmp_path / "s_variants.jsonl").read_text().splitlines()[1])["text"] == "a p0st"


def test_force_deletes_only_the_stale_dependents(tmp_path, monkeypatch):
    rows = _setup(tmp_path, monkeypatch)
    rows[1]["text"] = "a p05t"
    red_team.write_texts(tmp_path / "s_variants.jsonl", rows, "s", force=True)
    left = sorted(q.name for q in (tmp_path / "s_graphs").glob("*.json"))
    assert left == ["p1__spacing.json"]
    assert not (tmp_path / "s_recover" / "p1__leet.json").exists()
    picks = red_team.read_jsonl(tmp_path / "s_adaptive_finetune.jsonl")
    assert [r["vid"] for r in picks] == ["p1__spacing_adv_finetune"]   # the seed-0 pick of the changed vid is gone
    assert json.loads((tmp_path / "s_variants.jsonl").read_text().splitlines()[1])["text"] == "a p05t"


def test_vanished_vid_counts_as_changed(tmp_path, monkeypatch):
    rows = _setup(tmp_path, monkeypatch)
    with pytest.raises(SystemExit):
        red_team.write_texts(tmp_path / "s_variants.jsonl", rows[:2], "s")
