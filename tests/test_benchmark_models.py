"""The Models section of docs/benchmarks.md: per-tag counts, the figure data and the table against the result files."""
import json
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


def test_models_table_holds_the_values_of_the_result_files():
    results = {r["dataset"]: r for r in report.scored(report.read_results())}
    speed = report.read_models()
    lines = report.models_table(list(results.values())).splitlines()[2:]
    assert len(lines) == len(report.models(list(results.values())))
    for line in lines:
        cells = [c.strip() for c in line.strip("|").split("|")]
        label = next(m for m in speed if report.short(m) == cells[0])
        engine = lambda name: results[name]["engines"][label]  # noqa: E731
        shown = [float(re.match(r"[\d.]+", c).group()) for c in cells[2:10]]
        assert shown[:4] == [engine(n)["accuracy"] for n in report.FAIR]
        assert shown[4] == round(sum(engine(n)["accuracy"] for n in report.FAIR) / 4, 2)
        assert shown[5] == engine("bosque")["accuracy"]
        assert shown[6:] == [engine("pud")["surface_accuracy"], engine("bosque")["surface_accuracy"]]
        assert cells[10] == f"{speed[label]['tokens_per_second']:,}"


def test_fair_datasets_are_out_of_domain_for_every_model():
    for m in report.models(report.read_results()):
        assert not any(m["in_domain"][n] for n in report.FAIR), m["label"]


def test_models_json_rows_have_a_known_family():
    for label, row in report.read_models().items():
        assert row["family"] in report.FAMILY_ORDER, label
