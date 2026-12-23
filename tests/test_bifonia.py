"""The bifonia readers, the split rule, the homograph score and the committed result files. The rows are written by hand."""
import json
import sys

import pytest

from benchmarks import bifonia_report, run
from benchmarks.datasets import Sentence, bifonia_words
from benchmarks.run import homograph_hit
from train import label_batch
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


def test_table_and_figure_data_match_the_result_files():
    results = bifonia_report.read()
    assert (bifonia_report.RESULTS / "table.md").read_text(encoding="utf-8") == bifonia_report.table(results) + "\n"
    figure = json.loads((bifonia_report.IMG / "bifonia-homograph.json").read_text(encoding="utf-8"))
    assert figure == bifonia_report.plot_data(results)
    bifonia_report.check()


@pytest.mark.parametrize("name", bifonia_report.SETS)
def test_dataset_file_matches_the_result_files(name):
    data = json.loads((bifonia_report.ROOT / "benchmarks" / "results" / f"{name}.json").read_text(encoding="utf-8"))
    assert data["systems"] == {r["system"]: r["sets"][name] for r in bifonia_report.read()}
    for part, pos in data["homograph_pos"].items():
        assert {s[part]["homograph"]["rows"] for s in data["systems"].values() if part in s} == {sum(pos.values())}


def test_benchmarks_run_does_not_write_the_bifonia_files(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run", "--dataset", "bifonia-gold"])
    with pytest.raises(SystemExit):
        run.main()


def test_label_scores_match_the_committed_tags():
    data = json.loads((bifonia_report.ROOT / "benchmarks" / "results" / "label-batch-gold.json").read_text(encoding="utf-8"))
    assert len(data["tags"]) == data["labelled"] == data["sentences"] == 400
    for name, row in data["treebanks"].items():
        assert sum(len(tags.split()) for key, tags in data["tags"].items() if key.split(":")[0] == name) == row["tokens"]
    rows = [data["all"], *data["treebanks"].values()]
    assert all(r["accuracy"] == round(100 * r["correct"] / r["tokens"], 2) for r in rows)
    assert all(data["all"][k] == sum(r[k] for r in data["treebanks"].values()) for k in ("tokens", "correct"))
    assert sum(data["differences"].values()) == data["all"]["tokens"] - data["all"]["correct"]


def test_label_score_counts_the_joined_tag_of_a_surface_token():
    scores = label_batch.score({"pud:0": ["ADP", "NOUN"]}, {"pud:0": ["ADP+DET", "NOUN"], "pud:1": ["X"]})
    assert scores["all"] == {"tokens": 2, "correct": 1, "accuracy": 50.0}
    assert scores["differences"] == {"gold ADP+DET label ADP": 1}


def test_reply_lines_with_a_changed_token_or_an_unknown_tag_are_dropped():
    sentences = {"a": ["o", "jogo"], "b": ["eu", "jogo"], "c": ["um", "jogo"]}
    reply = "1\to/DET jogo/NOUN !\n2\tEu/PRON jogo/VERB\n3\tum/DET jogo/NOM"
    assert label_batch.parse_reply(reply, ["a", "b", "c"], sentences) == {"a": (["DET", "NOUN"], True)}
