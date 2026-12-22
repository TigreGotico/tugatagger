"""UD FEATS from tugamorph, and the FEATS scores of the benchmark. Expected values come from the UD feature pages."""
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks import report  # noqa: E402
from benchmarks.run import FEATURES, feats_result, feats_stats  # noqa: E402
from tugatagger import TugaTagger, _data  # noqa: E402
from tugatagger.tagsets import load, verb_feats  # noqa: E402


def test_verb_feats_preterite_first_person():
    assert verb_feats("pret_perf", 1, "sg") == {
        "Mood": "Ind", "Tense": "Past", "VerbForm": "Fin", "Person": "1", "Number": "Sing"}


def test_verb_feats_participle_takes_gender_and_number_from_the_form():
    assert verb_feats("participle", None, "fpl") == {"VerbForm": "Part", "Gender": "Fem", "Number": "Plur"}


def test_verb_feats_infinitive_has_no_mood_or_tense():
    assert verb_feats("infinitive", None, None) == {"VerbForm": "Inf"}


def test_verb_feats_unknown_reading_adds_nothing():
    assert verb_feats("none", None, None) == {}


def test_every_row_of_the_table_cites_a_ud_feature_page():
    spec = load("tugamorph_ud")
    for key in ("tense_mood", "person", "number"):
        for row in spec[key]:
            assert row["source"].startswith("ud_u/feat_"), row


def test_rules_engine_reads_feats_of_a_finite_verb_and_a_participle():
    pytest.importorskip("tugamorph")
    spans = TugaTagger(engine="rules").analyze("Ele comeu as maçãs cantadas.")
    by_text = {s.text: s for s in spans}
    assert by_text["comeu"].feats == {"Mood": "Ind", "Tense": "Past", "VerbForm": "Fin",
                                      "Person": "3", "Number": "Sing"}
    assert by_text["cantadas"].feats == {"VerbForm": "Part", "Gender": "Fem", "Number": "Plur"}
    assert by_text["Ele"].feats == {}


def test_rules_engine_without_tugamorph_has_no_feats(monkeypatch):
    monkeypatch.setattr(_data, "HAS_TUGAMORPH", False)
    assert [s.feats for s in TugaTagger(engine="rules").analyze("Ele comeu.")] == [None, None, None]


def _stats(tokens):
    """tokens: (gold UPOS, gold FEATS, predicted (UPOS, FEATS) or None)."""
    stats = Counter()
    for upos, feats, pred in tokens:
        feats_stats(stats, upos, feats, pred)
    return stats


def test_feats_scores_on_three_hand_tokens():
    stats = _stats([
        ("VERB", {"Mood": "Ind", "Tense": "Past", "Number": "Sing"},
         ("VERB", {"Mood": "Ind", "Tense": "Past", "Number": "Sing"})),
        ("VERB", {"Mood": "Imp", "Number": "Sing", "PronType": "Prs"},
         ("VERB", {"Mood": "Ind", "Number": "Sing"})),
        ("NOUN", {}, ("NOUN", {})),
    ])
    result = feats_result(stats)
    assert result["full"] == {"tokens": 2, "correct": 1, "accuracy": 50.0}
    assert result["core"] == {"tokens": 2, "correct": 1, "accuracy": 50.0}
    assert result["alltags"] == {"tokens": 3, "correct": 2, "accuracy": 66.67}
    assert result["features"]["Mood"] == {"tokens": 2, "correct": 1, "accuracy": 50.0}
    assert result["features"]["Number"] == {"tokens": 2, "correct": 2, "accuracy": 100.0}
    assert result["features"]["Gender"] == {"tokens": 0, "correct": 0, "accuracy": None}
    assert result["values"]["Mood=Imp"] == {"gold": 1, "predicted": 0, "correct": 0}
    assert result["values"]["Mood=Ind"] == {"gold": 1, "predicted": 2, "correct": 1}
    assert stats["verb"] == 2 and stats["verb_feats"] == 2


def test_unaligned_token_counts_as_wrong():
    stats = _stats([("VERB", {"Mood": "Ind"}, ("VERB", {"Mood": "Ind"})), ("VERB", {"Mood": "Ind"}, None)])
    assert feats_result(stats)["features"]["Mood"] == {"tokens": 2, "correct": 1, "accuracy": 50.0}


def test_engine_without_feats_is_null_not_zero():
    stats = _stats([("VERB", {"Mood": "Ind"}, ("VERB", None)), ("NOUN", {}, ("NOUN", None))])
    assert feats_result(stats) is None


def test_gold_without_feats_is_null():
    assert feats_result(_stats([("NOUN", {}, ("NOUN", {}))])) is None


def test_result_files_hold_null_for_engines_without_feats():
    for r in report.scored(report.read_results()):
        assert r["engines"]["dummy"]["feats"] is None
        assert r["engines"]["rules"]["feats"] is None


def test_feats_figure_data_matches_result_files():
    expected = report.feats_figure_data(report.read_results())
    stored = json.loads((ROOT / "docs" / "img" / "benchmarks-feats.json").read_text(encoding="utf-8"))
    assert stored == expected


def test_page_lists_the_values_the_engine_never_emits():
    results = report.read_results()
    assert "Mood=Imp" in report.never_emitted(results)
    assert FEATURES == report.FEATURES
