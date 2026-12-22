"""The Models section of docs/benchmarks.md: per-tag counts, the figure data and the table against the result files."""
import json
from fractions import Fraction
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks import report  # noqa: E402
from benchmarks.datasets import Sentence  # noqa: E402
from benchmarks.run import per_tag, score  # noqa: E402


class FixedTagger:
    engine = "fixed"

    def __init__(self, tags):
        self.tags = tags

    def analyze(self, text):
        raise AssertionError("not the rules engine")

    def tag(self, text):
        return list(zip(text.split(), self.tags))


def test_score_counts_each_gold_tag_with_its_correct_tokens():
    sentence = Sentence("s1", [("a", "DET", {}), ("casa", "NOUN", {}), ("vê", ["VERB", "AUX"], {}), ("bem", "ADV", {})])
    totals = score(FixedTagger(["DET", "VERB", "AUX", "ADJ"]), [sentence], None)
    assert per_tag(totals["all"][8]) == {
        "ADV": {"tokens": 1, "correct": 0}, "AUX": {"tokens": 1, "correct": 1},
        "DET": {"tokens": 1, "correct": 1}, "NOUN": {"tokens": 1, "correct": 0}}
    assert sum(c["correct"] for c in per_tag(totals["all"][8]).values()) == totals["all"][2] == 2


def test_figure_data_matches_result_files():
    results = report.read_results()
    for name, make in report.FIGURE_DATA.items():
        stored = json.loads((ROOT / "docs" / "img" / f"{name}.json").read_text(encoding="utf-8"))
        assert stored == make(results), name


def by_label(results):
    return {m["label"]: m for m in report.models(results)}


def test_best_of_family_is_the_ranked_model_with_the_highest_fair_macro():
    results = report.read_results()
    ms = report.models(results)
    best = {m["family"]: m for m in report.best_of_family(results)}
    for family, winner in best.items():
        ranked = [m for m in ms if m["family"] == family and m["ranked"]]
        assert winner["fair"] == max(m["fair"] for m in ranked)
    assert list(best) == [f for f in report.FAMILY_ORDER if f in best]


def test_best_table_holds_the_values_of_the_result_files():
    results = report.read_results()
    table = {r["dataset"]: r for r in report.scored(results)}
    speed = report.read_models()
    lines = report.best_table(results).splitlines()[2:]
    assert len(lines) == len(report.best_of_family(results))
    for line in lines:
        cells = [c.strip() for c in line.strip("|").split("|")]
        label = next(m for m in speed if report.short(m) == cells[0])
        engine = lambda name: table[name]["engines"][label]  # noqa: E731
        shown = [float(re.match(r"[\d.]+", c).group()) for c in cells[2:2 + 5]]
        assert shown[:4] == [engine(n)["accuracy"] for n in report.FAIR]
        exact = sum(Fraction(str(engine(n)["accuracy"])) for n in report.FAIR) / 4
        assert shown[4] == float(Fraction(int(exact * 100 + Fraction(1, 2)), 100))
        assert cells[-2] == f"{speed[label]['tokens_per_second']:,}"


def test_all_gold_table_has_one_row_per_model_and_one_cell_per_dataset():
    results = report.read_results()
    table = {r["dataset"]: r for r in report.scored(results)}
    speed = report.read_models()
    lines = report.all_gold_table(results).splitlines()
    names = [c.strip() for c in lines[0].strip("|").split("|")][3:-3]
    assert names == [r["dataset"] for r in report.scored(results)]
    assert len(lines) - 2 == len(report.models(results))
    for line in lines[2:]:
        cells = [c.strip() for c in line.strip("|").split("|")]
        label = next(m for m in speed if report.short(m) == cells[0])
        shown = [float(c.rstrip("*")) for c in cells[3:-3]]
        assert shown == [table[n]["engines"][label]["accuracy"] for n in names]


def test_every_model_has_every_dataset_and_a_raw_score_on_the_ud_sets():
    results = report.read_results()
    for m in report.models(results):
        assert set(m["gold"]) == {r["dataset"] for r in report.scored(results)}, m["label"]
        assert {"bosque", "gsd", "pud"} <= set(m["raw"]), m["label"]


def test_a_model_that_trained_on_a_fair_set_is_not_ranked():
    for m in report.models(report.read_results()):
        assert m["ranked"] == (not any(m["in_domain"][n] for n in report.FAIR)), m["label"]
    ranked = by_label(report.read_results())
    assert not ranked["onnx:bertimbau-base-full"]["ranked"]
    assert not ranked["onnx:linearsvc-window-v1-full-int16"]["ranked"]
    assert ranked["onnx:linearsvc-morph-v1-clean"]["ranked"]


def test_models_json_rows_have_a_known_family():
    for label, row in report.read_models().items():
        assert row["family"] in report.FAMILY_ORDER, label


def test_model_info_takes_the_treebanks_of_every_training_stage(tmp_path):
    from benchmarks.run import model_info

    trained = {"treebanks": ["bosque"], "init": {"treebanks": ["gsd", "bosque"], "init": {"treebanks": ["pud"]}}}
    (tmp_path / "tagger.json").write_text(json.dumps({"trained_on": trained}), encoding="utf-8")
    assert model_info(tmp_path) == {"model": tmp_path.name, "trained_on": ["bosque", "gsd", "pud"]}


def test_a_two_stage_model_is_in_domain_for_the_datasets_of_its_first_stage():
    ms = by_label(report.read_results())
    two_stage = ms["onnx:bertimbau-base-ud-bosque"]
    first_stage = ["bosque", "gsd", "petrogold", "porttinari", "dantestocks", "portjur", "alienista"]
    assert [n for n, flag in two_stage["in_domain"].items() if flag] == first_stage + ["floresta-bosque"]
    assert two_stage["ranked"]


def test_bertimbau_pt_pt_trained_on_two_fair_sets_so_it_is_not_ranked():
    ms = by_label(report.read_results())
    pt_pt = ms["onnx:bertimbau-base-pt-pt"]
    assert {n for n in report.FAIR if pt_pt["in_domain"][n]} == {"cintil", "cordial-sin"}
    assert not pt_pt["ranked"]
    assert ms["onnx:bertimbau-base-pt-br"]["ranked"]


def test_macro_rounds_a_tie_half_up_on_every_python_version():
    assert report.macro([92.43, 95.45, 94.50, 89.96]) == 93.09
    assert report.macro([0.01, 0.02]) == 0.02
    assert report.macro([]) is None
