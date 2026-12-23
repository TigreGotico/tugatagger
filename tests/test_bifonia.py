"""The bifonia readers, the split rule, the homograph score and the committed result files. The rows are written by hand."""
import json
import sys

import pytest

from benchmarks import bifonia_report, datasets, run
from benchmarks.datasets import DATASETS, Sentence, bifonia_words
from benchmarks.run import homograph_hit
from train import data, label_batch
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


def test_split_keeps_the_groups_apart():
    rows = [row(i, sense=sense) for sense in ("thirst", "seat") for i in range(10)]
    parts = bifonia_split("bifonia-wild", rows)
    for sense in ("thirst", "seat"):
        assert [sum(s.group[1] == sense for s in parts[p]) for p in ("test", "dev", "train")] == [2, 1, 7]


def test_reader_finds_the_homograph_after_a_contraction(monkeypatch):
    lines = [{"word": "jogo", "sense": "game", "pos": "NOUN", "tokens": ["Gosto", "do", "Jogo", "e", "jogo"],
              "upos": ["VERB", "ADP+DET", "NOUN", "CCONJ", "VERB"]},
             {"word": "jogo", "sense": "play", "pos": "VERB", "tokens": ["Joguei"], "upos": ["VERB"]}]
    monkeypatch.setattr(datasets, "_download", lambda ds, url: "\n".join(map(json.dumps, lines)).encode("utf-8"))
    first, second = datasets.bifonia_rows(DATASETS["bifonia-gold"])
    assert [t[0] for t in first.tokens] == ["Gosto", "de", "o", "Jogo", "e", "jogo"]
    assert (first.sent_id, first.homograph, first.pos, first.group) == ("gold-0", 3, "NOUN", ("jogo", "game"))
    assert second.homograph == -1
    parts = data.parts(DATASETS["bifonia-gold"])  # two groups of one row: both are test
    assert [len(parts[p]) for p in ("test", "dev", "train")] == [2, 0, 0]


def test_homograph_hit_folds_noun_propn_and_verb_aux():
    assert homograph_hit("PROPN", "NOUN") and homograph_hit("AUX", "VERB")
    assert homograph_hit("ADJ", "NOUN|ADJ") and not homograph_hit("ADP", "NOUN|VERB")
    assert not homograph_hit("NOUN", "VERB") and not homograph_hit("VERB", "NOUN") and not homograph_hit("ADJ", "NOUN")


class StubTagger:
    """Tags `x` as VERB, joins `a b` to one token and tags every other word as NOUN."""

    engine = "stub"

    def tag(self, text):
        return [(w, "VERB" if w == "x" else "NOUN") for w in text.replace("a b", "ab").split()]


def test_homograph_score_of_first_and_other_words():
    def sentence(words, homograph, pos):
        return Sentence("s", [(w, "NOUN", {}) for w in words.split()], homograph=homograph, pos=pos)

    rows = [sentence("x casa", 0, "VERB"), sentence("casa x", 0, "VERB"), sentence("casa verde", 0, "VERB"),
            sentence("casa x", 1, "VERB"), sentence("x casa", 1, "VERB"), sentence("casa casa", 1, "NOUN"),
            sentence("casa a b", 1, "NOUN"), sentence("casa", -1, "NOUN")]
    total = run.score(StubTagger(), rows, None)["all"]
    assert run.homograph_result(total[9]) == {
        "rows": 7, "accuracy": 42.86, "first_rows": 3, "first_accuracy": 33.33, "other_rows": 4, "other_accuracy": 50.0,
        "unaligned_rows": 1}
    assert run.homograph_result(run.score(StubTagger(), rows[-1:], None)["all"][9]) is None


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


def test_dataset_files_count_the_pos_of_the_homograph_rows(monkeypatch, tmp_path):
    ids = json.loads((bifonia_report.RESULTS / "sample-synth-test.json").read_text(encoding="utf-8"))["ids"]
    rows = [Sentence(ids[0], [("x", "NOUN", {})], homograph=0, pos="NOUN"), Sentence("other", [], homograph=0, pos="VERB"),
            Sentence(ids[1], [], pos="VERB")]
    monkeypatch.setattr(bifonia_report, "bifonia_sentences", lambda ds: {"test": rows})
    monkeypatch.setattr(bifonia_report, "ROOT", tmp_path)
    (tmp_path / "benchmarks" / "results").mkdir(parents=True)
    results = bifonia_report.read()
    bifonia_report.dataset_files(results)
    written = json.loads((tmp_path / "benchmarks" / "results" / "bifonia-synth.json").read_text(encoding="utf-8"))
    assert written["homograph_pos"] == {"test": {"NOUN": 1, "VERB": 1}, "sample": {"NOUN": 1}}
    assert len(written["systems"]) == len(results) and written["split"] == DATASETS["bifonia-synth"].split


def test_docs_page_matches_the_result_files():
    page = (bifonia_report.ROOT / "docs" / "bifonia.md").read_text(encoding="utf-8")
    results = bifonia_report.ROOT / "benchmarks" / "results"
    for name, part, label in (("bifonia-synth", "sample", "bifonia-synth, sample"),
                              ("bifonia-wild", "test", "bifonia-wild, test part"), ("bifonia-gold", "test", "bifonia-gold, test part")):
        data = json.loads((results / f"{name}.json").read_text(encoding="utf-8"))
        scores = {system: s[part]["homograph"]["accuracy"] for system, s in data["systems"].items()}
        best, worst = max(scores, key=scores.get), min(scores, key=scores.get)
        pos = data["homograph_pos"][part]
        noun = 100 * sum(n for tags, n in pos.items() if "NOUN" in tags.split("|")) / sum(pos.values())
        assert f"| {label} | `{best}`, {scores[best]:.2f} | `{worst}`, {scores[worst]:.2f} | {noun:.2f} |" in page
    labels = json.loads((results / "label-batch-gold.json").read_text(encoding="utf-8"))
    for name, r in {**labels["treebanks"], "all": labels["all"]}.items():
        assert f"| {name} | {r['tokens']:,} | {r['accuracy']:.2f}% |" in page.lower()


def test_benchmarks_run_does_not_write_the_bifonia_files(monkeypatch):
    assert not set(run.NAMES) & set(bifonia_report.SETS)
    monkeypatch.setattr(sys, "argv", ["run", "--dataset", "bifonia-gold"])
    with pytest.raises(SystemExit) as error:
        run.main()
    assert error.value.code == 2  # argparse: invalid choice


def test_label_scores_match_the_committed_tags():
    data = json.loads((bifonia_report.ROOT / "benchmarks" / "results" / "label-batch-gold.json").read_text(encoding="utf-8"))
    assert len(data["tags"]) == data["labelled"] == data["sentences"] == 400
    for name, r in data["treebanks"].items():
        assert sum(len(tags.split()) for key, tags in data["tags"].items() if key.split(":")[0] == name) == r["tokens"]
    rows = [data["all"], *data["treebanks"].values()]
    assert all(r["accuracy"] == round(100 * r["correct"] / r["tokens"], 2) for r in rows)
    assert all(data["all"][k] == sum(r[k] for r in data["treebanks"].values()) for k in ("tokens", "correct"))
    assert sum(data["differences"].values()) == data["all"]["tokens"] - data["all"]["correct"]


GOLD = {"pud:0": ["ADP+DET", "NOUN"], "gsd:0": ["ADP+DET", "VERB", "X"], "pud:1": ["X"]}


def test_label_score_counts_the_joined_tag_of_a_surface_token():
    scores = label_batch.score({"pud:0": ["ADP", "NOUN"], "gsd:0": ["ADP", "NOUN", "X"]}, GOLD)
    assert scores["all"] == {"tokens": 5, "correct": 2, "accuracy": 40.0}
    assert scores["treebanks"] == {"pud": {"tokens": 2, "correct": 1, "accuracy": 50.0},
                                   "gsd": {"tokens": 3, "correct": 1, "accuracy": 33.33}}
    assert list(scores["differences"].items()) == [("gold ADP+DET label ADP", 2), ("gold VERB label NOUN", 1)]
    with pytest.raises(AssertionError):
        label_batch.score({"pud:0": ["ADP"]}, GOLD)


def test_check_finds_a_changed_tag(monkeypatch, tmp_path):
    monkeypatch.setattr(label_batch, "gold_sample", lambda count: ({}, GOLD))
    labels = {"pud:0": ["ADP+DET", "VERB"], "gsd:0": ["ADP+DET", "VERB", "X"], "pud:1": ["X"]}
    file = {"ud_release": label_batch.UD_RELEASE, "sentences": 3, **label_batch.score(labels, GOLD),
            "tags": {key: " ".join(tags) for key, tags in labels.items()}}
    path = tmp_path / "gold.json"
    path.write_text(json.dumps(file), encoding="utf-8")
    label_batch.check(path)
    file["tags"]["pud:1"] = "NOUN"
    path.write_text(json.dumps(file), encoding="utf-8")
    with pytest.raises(AssertionError):
        label_batch.check(path)


def test_reply_lines_with_a_changed_token_or_an_unknown_tag_are_dropped():
    sentences = {"a": ["do", "km/h"], "b": ["eu", "jogo"], "c": ["um", "jogo"]}
    reply = "1\tdo/ADP+DET km/h/NOUN !\n1\tdo/ADP km/h/NOUN\n2\tEu/PRON jogo/VERB\n3\tum/DET jogo/NOM\n4\tx/X\n0\tum/DET jogo/NOUN"
    assert label_batch.parse_reply(reply, ["a", "b", "c"], sentences) == {"a": (["ADP+DET", "NOUN"], True)}
