"""Loader, alignment and docs-freshness checks for the benchmark harness. No network."""
import gzip
import io
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks import report  # noqa: E402
from benchmarks import datasets  # noqa: E402
from benchmarks.datasets import DATASETS, _bosque_variety, parse_conllu  # noqa: E402
from benchmarks.run import accepts, align  # noqa: E402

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


def test_accepts_a_set_of_upos_values():
    assert accepts("NOUN", "NOUN") and not accepts("NOUN", "ADJ")
    assert accepts(["VERB", "ADJ"], "ADJ") and not accepts(["VERB", "ADJ"], "NOUN")


def _ds(name):
    return DATASETS[name]


def test_macmorpho_reader(monkeypatch):
    # Lines copied from the NLTK mac_morpho files: em_PREP|+ a_ART, 25_N|AP, ._.
    text = "Jersei_N\natinge_V\nem_PREP|+\na_ART\n25_N|AP\npré_PDEN\n._.\nSim_IN\n?_?\n"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("mac_morpho/ag94ab12.txt", text.encode("latin-1"))
    monkeypatch.setattr(datasets, "_download", lambda ds, url: buf.getvalue())
    sentences = datasets.read_macmorpho(_ds("macmorpho"))
    assert [[t[0] for t in s.tokens] for s in sentences] == [
        ["Jersei", "atinge", "em", "a", "25", "pré", "."], ["Sim", "?"]]
    assert [t[1] for t in sentences[0].tokens] == ["NOUN", ["VERB", "AUX"], "ADP", "DET", "NOUN", None, "PUNCT"]


def test_tycho_reader_skips_locators_and_duplicate_folders(monkeypatch):
    # Tokens copied from pos2016.html and a_001_pos.txt: Creio/VB-P, A-001,03.1/ID, ./PONFP.
    text = "<P_01>/CODE Creio/VB-P em/P A-001,03.1/ID ./PONFP Os/D-P homens/N-P ./PONFP"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("a_001_pos.txt", text)
        z.writestr("../pos/a_001_pos.txt", text)
    monkeypatch.setattr(datasets, "_download", lambda ds, url: buf.getvalue())
    sentences = datasets.read_tycho(_ds("tycho"))
    assert [[t[0] for t in s.tokens] for s in sentences] == [["Creio", "em", "."], ["Os", "homens", "."]]
    assert [t[1] for t in sentences[0].tokens] == ["VERB", "ADP", None]


def test_floresta_reader(monkeypatch):
    ad = (b"CF1-1 PT no governo\nA1\nUTT:acl\n=SUBJ:np\n==H:prop('PT' M S)\tPT\n=SA:pp\n"
          b"==H:prp('em' <sam->)\tem\n==P<:np\n===>N:art('o' <-sam> <artd> M S)\to\n"
          b"===H:n('governo' M S)\tgoverno\n=,\n==H:n('Pesquisa_Datafolha' F S)\tPesquisa_Datafolha\n\n</s>\n")
    monkeypatch.setattr(datasets, "_download", lambda ds, url: gzip.compress(ad))
    ds = _ds("floresta-bosque")
    sentences = datasets.read_floresta_ad(ds)
    assert len(sentences) == 2 and sentences[0].sent_id == "CF1-1"  # the stub serves the file for each of the two URLs
    assert [(t[0], t[1]) for t in sentences[0].tokens] == [
        ("PT", "PROPN"), ("em", "ADP"), ("o", "DET"), ("governo", "NOUN"), (",", "PUNCT"),
        ("Pesquisa_Datafolha", None)]


def test_every_dataset_has_a_result_file_with_its_split_and_license():
    for name, ds in DATASETS.items():
        result = json.loads((report.RESULTS / f"{name}.json").read_text(encoding="utf-8"))
        assert (result["dataset"], result["license"]) == (name, ds.license)
        if ds.unavailable:
            assert (result["status"], result["reason"]) == ("data not available", ds.unavailable)
        else:
            assert result["split"] == ds.split


def test_docs_page_matches_result_files():
    results = report.read_results()
    assert report.PAGE.read_text(encoding="utf-8") == report.render(results)


def test_figure_data_matches_result_files():
    expected = report.figure_data(report.read_results())
    stored = json.loads((ROOT / "docs" / "img" / "benchmarks.json").read_text(encoding="utf-8"))
    assert stored == expected
