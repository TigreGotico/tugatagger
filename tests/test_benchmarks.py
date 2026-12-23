"""Loader, alignment and docs-freshness checks for the benchmark harness. No network."""
import gzip
import importlib.metadata
import io
import json
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks import report  # noqa: E402
from benchmarks import datasets  # noqa: E402
from benchmarks.datasets import DATASETS, _bosque_variety, parse_conllu  # noqa: E402
from benchmarks.run import accepts, align, versions  # noqa: E402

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


# Real lines of UD_Portuguese-CINTIL r2.19 (sent_id 34561, a verb with an enclitic, and a contraction
# of a preposition with a name).
CINTIL = """\
# sent_id = 34561
# text = Os computadores eram primitivos pelos padrões actuais .
1\tOs\tos\tDET\tDA\tDefinite=Def|Gender=Masc|Number=Plur|PronType=Art\t2\tdet\t_\t_
2\tcomputadores\tcomputador\tNOUN\tCN\tGender=Masc|Number=Plur\t4\tnsubj\t_\t_
3\teram\tser\tAUX\tV\tMood=Ind\t4\tcop\t_\t_
4\tprimitivos\tprimitivo\tADJ\tADJ\tGender=Masc|Number=Plur\t0\troot\t_\t_
5-6\tpelos\t_\t_\t_\t_\t_\t_\t_\t_
5\tpor_\tpor_\tADP\tPREP\t_\t7\tcase\t_\t_
6\tos\tos\tDET\tDA\tDefinite=Def|Gender=Masc|Number=Plur|PronType=Art\t7\tdet\t_\t_
7\tpadrões\tpadrão\tNOUN\tCN\tGender=Masc|Number=Plur\t4\tobl\t_\t_

# sent_id = X
# text = Vai encontrá-la lá de_s .
1\tVai\tir\tVERB\tV\t_\t0\troot\t_\t_
2-3\tencontrá-la\t_\t_\t_\t_\t_\t_\t_\t_
2\tencontrá#\tencontrar\tVERB\tINF\t_\t1\txcomp\t_\t_
3\t-la\t-la\tPRON\tCL\t_\t2\tobj\t_\t_
4\tlá\tlá\tADV\tADV\t_\t1\tadvmod\t_\t_
5\tsum_\t_\tX\tX\t_\t1\tdep\t_\t_

"""


def test_parse_conllu_strips_cintil_multiword_marks():
    sentences = parse_conllu(CINTIL.splitlines(keepends=True))
    assert [f for f, _, _ in sentences[0].tokens] == [
        "Os", "computadores", "eram", "primitivos", "por", "os", "padrões"]
    assert [f for f, _, _ in sentences[1].tokens] == ["Vai", "encontrá", "la", "lá", "sum_"]
    assert [u for _, u, _ in sentences[1].tokens] == ["VERB", "VERB", "PRON", "ADV", "X"]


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


def test_versions_reports_a_missing_optional_package(monkeypatch):
    real_version = importlib.metadata.version

    def without_brill(name):
        if name == "brill-postagger":
            raise importlib.metadata.PackageNotFoundError(name)
        return real_version(name)

    monkeypatch.setattr(importlib.metadata, "version", without_brill)
    assert versions()["brill-postagger"] == "not installed"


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


def test_every_dataset_has_a_result_file_with_its_split_and_license(monkeypatch):
    for ds in DATASETS.values():
        monkeypatch.delenv(ds.env_var, raising=False)
    for name, ds in DATASETS.items():
        result = json.loads((report.RESULTS / f"{name}.json").read_text(encoding="utf-8"))
        assert (result["dataset"], result["license"]) == (name, ds.license)
        if ds.missing():
            assert (result["status"], result["reason"], result["access"]) == ("data not available", ds.missing(), ds.access)
            assert result["corpus_status"] == ds.status
        else:
            assert result["split"] == ds.split


def test_a_gated_corpus_without_its_directory_is_data_not_available(monkeypatch):
    ds = _ds("cintil-definitions")
    monkeypatch.delenv(ds.env_var, raising=False)
    assert ds.env_var == "TUGATAGGER_BENCH_CINTIL_DEFINITIONS_DIR"
    assert ds.missing().startswith(f"Set {ds.env_var} ") and "portulanclarin.net" in ds.missing()
    with pytest.raises(datasets.DataNotAvailable):
        datasets.load(ds)
    monkeypatch.setenv(ds.env_var, "/somewhere")
    assert ds.missing() == ""


def test_every_dataset_has_a_reader_or_names_why_not():
    for ds in DATASETS.values():
        assert ds.reader or ds.repo or ds.unavailable
    assert {n for n, d in DATASETS.items() if d.status == "format undocumented"} == {"c-oral-rom"}
    assert {n for n, d in DATASETS.items() if d.status == "reader unverified"} == {
        "cetempublico", "cetenfolha", "colonia"}


def _gated(monkeypatch, tmp_path, name, files, encoding="utf-8"):
    ds = _ds(name)
    for filename, text in files.items():
        (tmp_path / filename).write_text(text, encoding=encoding)
    monkeypatch.setenv(ds.env_var, str(tmp_path))
    return ds.reader(ds)


def test_cintil_definitions_reader(monkeypatch, tmp_path):
    # Layout of LX-Definitions: LT4ELAna XML, one `<tok>` per word, `_` on the contraction head, `#` and a hyphen on a clitic, `*` marks on punctuation. The words are invented.
    xml = ('<LT4ELAna><par id="p1"><s id="s1"><tok base="o" class="word" ctag="DA" id="t1" msd="ms" sp="y">O</tok>'
           '<markedTerm id="z1"><tok base="gato" class="word" ctag="CN" id="t2" msd="ms">gato</tok></markedTerm>'
           '<tok base="de_" class="word" ctag="PREP" id="t3">de_</tok><tok base="o" class="word" ctag="DA" id="t4">o</tok>'
           '<tok class="punctuation" ctag="PNT" id="t5">.</tok></s>'
           '<s id="s2" rend="P"><tok base="ana" class="word" ctag="PNM" id="t6">Ana</tok>'
           '<tok base="encontrar" class="word" ctag="V" id="t7">encontrá#</tok><tok base="o" class="word" ctag="CL" id="t8">-lo</tok>'
           '<tok class="punctuation" ctag="PNT" id="t9">\\*&quot;</tok><tok class="punctuation" ctag="PNT" id="t10">*?</tok>'
           '<tok class="word" ctag="PP" id="t11">xyz</tok><tok class="word" ctag="CL" id="t12">_</tok></s></par></LT4ELAna>')
    sentences = _gated(monkeypatch, tmp_path, "cintil-definitions", {"a.xml": xml, "a.dtd": "<!ELEMENT s ANY>"})
    assert [s.sent_id for s in sentences] == ["a-s1", "a-s2"]
    assert [t[:2] for t in sentences[0].tokens] == [("O", "DET"), ("gato", "NOUN"), ("de", "ADP"), ("o", "DET"), (".", "PUNCT")]
    assert sentences[0].tags == ("DA", "CN", "PREP", "DA", "PNT")
    assert [t[:2] for t in sentences[1].tokens] == [
        ("Ana", "PROPN"), ("encontrá", "VERB"), ("lo", "PRON"), ('"', "PUNCT"), ("?", "PUNCT"), ("xyz", None), ("_", None)]
    assert sentences[1].tags[-1] == "_"


def test_cintil_corpus_reader(monkeypatch, tmp_path):
    # Layout of the CINTIL .col files: Latin-1, CRLF, token, lemma, POS#inflection, entity tag. The words are invented.
    written = ('<?xml version="1.0"?>\r\n<cintil>\r\n<excerpt id="1">\r\n<header>\r\n<genre>News</genre>\r\n</header>\r\n<text>\r\n'
               '<s id="1" paragraph="1" excerpt="1">\r\nA\t==\tDA#fs\tO\r\ncasa\t==\tCN#fs\tO\r\nde_\t==\tPREP\tO\r\n'
               'o\t==\tDA#ms\tO\r\nRui\t==\tPNM\tB-PER\r\n,*\t==\tPNT\tO\r\n</s></p>\r\n'
               '<s id="2" paragraph="2" excerpt="1">\r\n\\*(\t==\tPNT\tO\r\nAh\t==\tITJ\tO\r\n'
               'não\tNÃO\tADV\tO\r\nvê#\tVER\tINF#ninf\tO\r\n-lo\to\tCL#gm3\tO\r\n\\*o*\t==\tPNT\tO\r\n\\*\t==\tPNT\tO\r\n_\t==\tCL#gm3\tO\r\ntê#-CL-ia\tTER\tV#c-3s\tO\r\n</s></p>\r\n</text>\r\n</excerpt>\r\n</cintil>\r\n')
    spoken = ('<cintil>\r\n<excerpt id="7">\r\n<header>\r\n<Participants>\r\nBEN, Ana, (woman)\r\n</Participants>\r\n</header>\r\n<text>\r\n'
              '<p id="9"><s id="5" paragraph="9" excerpt="7">\r\n*BEN:\t==\tNONL\r\nmas\t==\tCJ\tO\r\n'
              '<\t==\tNONL\r\neh\t==\tFRAG\tO\r\nJoão\t==\tPNM\tB-PER\r\n</s></p>\r\n//\r\n</text>\r\n</excerpt>\r\n</cintil>\r\n')
    sentences = _gated(monkeypatch, tmp_path, "cintil-corpus", {"CINTIL-SPOKEN_x.col": spoken, "v2_CINTIL-WRITTEN_x.col": written}, encoding="latin-1")
    assert [s.sent_id for s in sentences] == ["spoken-5", "written-1", "written-2"]
    assert [t[:2] for t in sentences[0].tokens] == [("mas", ["CCONJ", "SCONJ"]), ("eh", None), ("João", "PROPN")]
    assert sentences[0].tags == ("CJ", "FRAG", "PNM")
    assert [t[:2] for t in sentences[1].tokens] == [
        ("A", "DET"), ("casa", "NOUN"), ("de", "ADP"), ("o", "DET"), ("Rui", "PROPN"), (",", "PUNCT")]
    assert [t[:2] for t in sentences[2].tokens] == [("(", "PUNCT"), ("Ah", "INTJ"), ("não", "ADV"), ("vê", "VERB"), ("lo", "PRON"),
        ("o", "PUNCT"), ("*", "PUNCT"), ("_", None), ("têia", None)]


def test_cintil_upos_reader_reads_the_contracted_tsv(monkeypatch, tmp_path):
    # Layout of cintil-upos-contracted.tsv: token TAB tag, a blank line after each sentence, "ADP+DET" for a contraction. The words are invented.
    tsv = "O\tDET\ngato\tNOUN\nno\tADP+DET\nvê#\tVERB\n-lo\tPRON\n_\tPUNCT\ntê#-CL-ia\tVERB\n.\tPUNCT\n\nque\tINT\ndá-lhe\tPRON+PRON\n\n"
    expanded = "O\tDET\nem_\tADP\no\tDET\n\n"
    sentences = _gated(monkeypatch, tmp_path, "cintil-upos", {"cintil-upos-contracted.tsv": tsv, "cintil-upos.tsv": expanded})
    assert len(sentences) == 2
    assert sentences[0].tokens == [("O", "DET", {}), ("gato", "NOUN", {}), ("no", "ADP", {}), ("vê", "VERB", {}), ("lo", "PRON", {}),
                                    ("_", None, {}), ("têia", None, {}), (".", "PUNCT", {})]
    assert sentences[0].tags == ("DET", "NOUN", "ADP+DET", "VERB", "PRON", "PUNCT", "VERB", "PUNCT")
    assert sentences[1].tokens == [("que", None, {}), ("dá-lhe", "PRON", {})]
    assert datasets.load(_ds("cintil-upos")) == sentences[:1]


def test_cintil_gated_corpora_subsample_to_about_100k_tokens():
    assert [DATASETS[n].every for n in ("cintil-definitions", "cintil-upos", "cintil-corpus")] == [3, 10, 10]


def test_palavras_reader_for_cetempublico_and_cetenfolha(monkeypatch, tmp_path):
    # Vertical text, one token per line: word, lemma, pos. Pos values are the AC/DC word classes. The saved page lists none for punctuation, so that pos is empty and the token text decides. The words are invented.
    vrt = ("<ext n=1 sec=nd sem=91a>\n<s>\nO\to\tDET_artd\nsol\tsol\tN\nbrilhou\tbrilhar\tV\n,\t,\t\n"
           "do\tde+o\tPRP+DET\nRui\tRui\tPROP\n.\t.\t\n</s>\n<s>\nEla\tela\tPERS\n</s>\n</ext>\n")
    for name in ("cetempublico", "cetenfolha"):
        sentences = _gated(monkeypatch, tmp_path, name, {"a.vrt": vrt}, encoding="latin-1")
        assert [t[:2] for t in sentences[0].tokens] == [
            ("O", ["DET", "PRON"]), ("sol", "NOUN"), ("brilhou", ["VERB", "AUX"]), (",", "PUNCT"), ("do", None), ("Rui", "PROPN"), (".", "PUNCT")]
        assert sentences[1].tokens[0][:2] == ("Ela", "PRON")


def test_colonia_reader(monkeypatch, tmp_path):
    # TreeTagger output: token, tag, lemma. Tags are the Table 3 tags of the Colonia paper. The words are invented.
    text = "A\tDET\to\nmesa\tNOM\tmesa\nde\tPREP\tde\nmadeira\tNOM\tmadeira\n.\tSENT\t.\nOh\tI\toh\n!\tSENT\t!\n"
    sentences = _gated(monkeypatch, tmp_path, "colonia", {"a.txt": text})
    assert [[t[:2] for t in s.tokens] for s in sentences] == [
        [("A", "DET"), ("mesa", "NOUN"), ("de", "ADP"), ("madeira", "NOUN"), (".", "PUNCT")], [("Oh", "INTJ"), ("!", "PUNCT")]]


def test_cordial_sin_reader(monkeypatch):
    # Columns: location, token, POS, lemma, phonetic form. Tags are printed in the CORDIAL-SIN POS manual. The words are invented.
    text = ("XYZ\tA\tD-F\to\t\nXYZ\tcasas\tN-P\tcasa\t\nXYZ\tvinham\tVB-D-3P\tvir\t\nXYZ\tcom\tP+D\tcom+o\t\n"
            "XYZ\t--\t--\t\t\nXYZ\t\t--\t\t\nXYZ\t.\t.\t.\t\nXYZ\tVá\tVB-I-2S\tir\t\nXYZ\t:\t.\t:\t\nXYZ\tbem\tADV\tbem\t\n\n"
            "ABC\tSim\tINTJ\tsim\t\n")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("annotation_corpus.txt", text.encode("utf-8"))
    monkeypatch.setattr(datasets, "_download", lambda ds, url: buf.getvalue())
    sentences = datasets.read_cordial_sin(_ds("cordial-sin"))
    assert [[t[0] for t in s.tokens] for s in sentences] == [
        ["A", "casas", "vinham", "com", "--", "."], ["Vá", ":", "bem"], ["Sim"]]
    assert [t[1] for t in sentences[0].tokens] == ["DET", "NOUN", "VERB", None, None, "PUNCT"]
    assert sentences[1].tokens[0] == ("Vá", "VERB", {"VerbForm": "Fin", "Mood": "Imp", "Person": "2", "Number": "Sing"})


def test_docs_page_matches_result_files():
    results = report.read_results()
    assert report.PAGE.read_text(encoding="utf-8") == report.render(results)


def test_figure_data_matches_result_files():
    expected = report.figure_data(report.read_results())
    stored = json.loads((ROOT / "docs" / "img" / "benchmarks.json").read_text(encoding="utf-8"))
    assert stored == expected


def test_onnx_engine_column_is_named_after_the_model_directory():
    from benchmarks.run import onnx_label
    assert onnx_label("out/linearsvc") == "onnx:linearsvc"


def test_rules_engines_are_an_ablation_of_the_optional_packages():
    from benchmarks.run import ENGINES
    rules = {name: set(blocked) for name, (kind, blocked) in ENGINES.items() if kind == "rules"}
    assert rules == {"rules": {"tugamorph", "tugalex"}, "rules+tugamorph": {"tugalex"},
                     "rules+lexicon": {"tugamorph"}, "rules+tugamorph+lexicon": set()}


def test_spacy_and_stanza_are_pretrained_on_bosque_only():
    from benchmarks.run import ENGINES, PRETRAINED
    from train.data import in_domain
    assert {"spacy", "stanza"} <= set(ENGINES)
    for engine in ("spacy", "stanza"):
        trained_on = PRETRAINED[engine][1]
        assert [n for n in DATASETS if in_domain(n, trained_on)] == ["bosque", "floresta-bosque"]
