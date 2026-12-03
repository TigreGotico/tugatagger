"""Loader, alignment and docs-freshness checks for the benchmark harness. No network."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks import report  # noqa: E402
from benchmarks.datasets import DATASETS, _bosque_variety, parse_conllu  # noqa: E402
from benchmarks.run import align  # noqa: E402

CONLLU = """\
# sent_id = CF1-1
# text = Vou ao mar.
1\tVou\tir\tVERB\t_\tMood=Ind|Number=Sing\t0\troot\t_\t_
2-3\tao\t_\t_\t_\t_\t_\t_\t_\t_
2\ta\ta\tADP\t_\t_\t4\tcase\t_\t_
3\to\to\tDET\t_\tDefinite=Def|Gender=Masc\t4\tdet\t_\t_
3.1\tx\tx\tNOUN\t_\t_\t_\t_\t_\t_
4\tmar\tmar\tNOUN\t_\tGender=Masc\t1\tobl\t_\t_
5\t.\t.\tPUNCT\t_\t_\t1\tpunct\t_\t_

# sent_id = CP2-1
1\tSim\tsim\tINTJ\t_\t_\t0\troot\t_\t_

"""


def test_parse_conllu_keeps_syntactic_words():
    sentences = parse_conllu(CONLLU.splitlines(keepends=True))
    assert [s.sent_id for s in sentences] == ["CF1-1", "CP2-1"]
    assert [(f, u) for f, u, _ in sentences[0].tokens] == [
        ("Vou", "VERB"), ("a", "ADP"), ("o", "DET"), ("mar", "NOUN"), (".", "PUNCT")]
    assert sentences[0].tokens[2][2] == {"Definite": "Def", "Gender": "Masc"}


def test_bosque_variety_from_sent_id_prefix():
    assert _bosque_variety("CF1-1") == "pt-BR"
    assert _bosque_variety("CP2-1") == "pt-PT"


def test_align_same_tokens():
    assert align(["a", "b"], [("a", "X"), ("b", "Y")]) == ["X", "Y"]


def test_align_engine_splits_a_gold_token():
    # "d'água" is one gold token; the engine returns three: not aligned, the rest is.
    got = align(["d'água", "."], [("d", "ADP"), ("'", "PUNCT"), ("água", "NOUN"), (".", "PUNCT")])
    assert got == [None, "PUNCT"]


def test_align_engine_changed_the_text():
    assert align(["ab", "c"], [("ab", "X")]) == [None, None]


def test_every_dataset_has_a_result_file_with_its_split_and_license():
    for name, ds in DATASETS.items():
        result = json.loads((report.RESULTS / f"{name}.json").read_text(encoding="utf-8"))
        assert (result["dataset"], result["split"], result["license"]) == (name, ds.split, ds.license)


def test_docs_page_matches_result_files():
    results = report.read_results()
    assert report.PAGE.read_text(encoding="utf-8") == report.render(results)


def test_figure_data_matches_result_files():
    expected = report.figure_data(report.read_results())
    stored = json.loads((ROOT / "docs" / "img" / "benchmarks.json").read_text(encoding="utf-8"))
    assert stored == expected
