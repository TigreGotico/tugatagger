"""The bifonia readers, the split rule and the homograph score. The rows are written by hand."""
from benchmarks.datasets import Sentence, bifonia_words
from benchmarks.run import homograph_hit
from train.data import bifonia_split, sentence_hash


def row(i, word="sede", sense="thirst", text=None):
    return Sentence(f"gold-{i}", [(text or f"frase{i}", "NOUN", {})], group=(word, sense))


def test_contraction_splits_to_its_words():
    assert bifonia_words("dos", "ADP+DET") == [("de", "ADP"), ("os", "DET")]
    assert bifonia_words("Pelo", "ADP+DET") == [("Por", "ADP"), ("o", "DET")]
    assert bifonia_words("casa", "NOUN") == [("casa", "NOUN")]


def test_verb_with_clitic_stays_whole_with_no_upos():
    assert bifonia_words("tornou-se", "VERB+PRON") == [("tornou-se", None)]


def test_group_sizes_of_the_split():
    sizes = {}
    for n in (1, 2, 3, 5, 10, 15):
        parts = bifonia_split("bifonia-gold", [row(i) for i in range(n)])
        sizes[n] = tuple(len(parts[p]) for p in ("test", "dev", "train"))
    assert sizes == {1: (1, 0, 0), 2: (1, 0, 1), 3: (1, 0, 2), 5: (1, 1, 3), 10: (2, 1, 7), 15: (3, 2, 10)}


def test_split_orders_by_sentence_hash_and_is_stable():
    rows = [row(i) for i in range(10)]
    first = bifonia_split("bifonia-gold", rows)
    assert first == bifonia_split("bifonia-gold", list(reversed(rows)))
    by_hash = sorted(rows, key=lambda s: sentence_hash([t[0] for t in s.tokens]))
    assert first["test"] == by_hash[:2] and first["dev"] == by_hash[2:3]


def test_synth_split_gives_every_10th_train_row_to_dev():
    rows = [row(i) for i in range(25)] + [Sentence("test-0", [("x", "NOUN", {})], group=("sede", "thirst"))]
    parts = bifonia_split("bifonia-synth", rows)
    assert [s.sent_id for s in parts["dev"]] == ["gold-9", "gold-19"]
    assert [s.sent_id for s in parts["test"]] == ["test-0"] and len(parts["train"]) == 23


def test_homograph_hit_folds_noun_propn_and_verb_aux():
    assert homograph_hit("PROPN", "NOUN") and homograph_hit("AUX", "VERB")
    assert homograph_hit("ADJ", "NOUN|ADJ") and not homograph_hit("ADP", "NOUN|VERB")
