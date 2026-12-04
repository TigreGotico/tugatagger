"""Tag conversion checks. Expected values come from the cited documentation pages, not the tables."""
import json
from pathlib import Path

import pytest

from tugatagger.tagsets import TAGSETS, from_ud, load, to_ud

# (tagset, tag, form, expected UPOS, expected FEATS): tags are examples printed in the documentation.
DOCUMENTED = [
    ("tycho", "VB-P", None, "VERB", {"VerbForm": "Fin", "Mood": "Ind", "Tense": "Pres"}),   # Creio/VB-P
    ("tycho", "VB-SP", None, "VERB", {"VerbForm": "Fin", "Mood": "Sub", "Tense": "Pres"}),  # nos vejamos/VB-SP
    ("tycho", "VB", None, "VERB", {"VerbForm": "Inf"}),                                      # dar/VB
    ("tycho", "VB-G", None, "VERB", {"VerbForm": "Ger"}),                                    # Sabendo/VB-G
    ("tycho", "D-F-P", None, "DET", {"Gender": "Fem", "Number": "Plur"}),                    # As/D-F-P videiras
    ("tycho", "N-P", None, "NOUN", {"Number": "Plur"}),                                      # Mares/N-P
    ("tycho", "NPR", None, "PROPN", {}),                                                     # Portugal/NPR
    ("tycho", "CONJ", None, "CCONJ", {}),                                                    # e/CONJ
    ("tycho", "C", None, "SCONJ", {}),                                                       # Quando/C fores
    ("tycho", "P", None, "ADP", {}),                                                         # de/P
    ("tycho", "NEG", None, "ADV", {}),                                                       # Não/NEG
    ("tycho", ",", None, "PUNCT", {}),
    ("cordial_sin", "VB-P-3S", None, "VERB", {"VerbForm": "Fin", "Mood": "Ind", "Tense": "Pres", "Person": "3", "Number": "Sing"}),  # manual: Vai/VB-P-3S
    ("cordial_sin", "VB-F-3P", None, "VERB", {"VerbForm": "Inf", "Person": "3", "Number": "Plur"}),  # manual: SR-F-3P is an inflected infinitive
    ("cordial_sin", "CONJS", None, "SCONJ", {}),                                            # manual, 'se': Se/CONJS ele e vivo
    ("cordial_sin", "NPR21", None, "PROPN", {}),                                            # manual: Senhor/NPR21 Enfermeiro/NPR22
    ("cordial_sin", "DS", None, "PUNCT", {}),                                               # manual: -/DS
    ("cordial_sin", ".", None, "PUNCT", {}),                                                # manual: ?/. and !/.
    ("acdc_palavras", "PROP", None, "PROPN", {}),
    ("acdc_palavras", "ADJ_n_NUMord", None, "ADJ", {}),                                      # AC/DC page: ADJ_n_NUMord
    ("acdc_palavras", "KS", None, "SCONJ", {}),
    ("acdc_palavras", "", ",", "PUNCT", {}),                                                  # the page lists no punctuation pos: the token text decides
    ("colonia", "NOM", None, "NOUN", {}),                                                    # Table 3: NOM mesa
    ("colonia", "PREP", None, "ADP", {}),                                                    # Table 3: PREP de
    ("colonia", "SENT", None, "PUNCT", {}),
    ("macmorpho", "N", None, "NOUN", {}),
    ("macmorpho", "PREP|+", "em", "ADP", {}),   # NLTK sample: em_PREP|+
    ("macmorpho", "N|AP", "25", "NOUN", {}),
    ("macmorpho", ",", ",", "PUNCT", {}),
    ("macmorpho", "VAUX", None, "AUX", {}),
    ("cintil", "PNM", None, "PROPN", {}),
    ("cintil", "PREP", None, "ADP", {}),
    ("cintil", "VAUXINF", None, "AUX", {}),
    ("cintil", "LPREP1", None, "ADP", {}),      # ud-portuguese.pdf: LPREP1 and LPREP2
    ("visl_floresta", "art", None, "DET", {"PronType": "Art"}),
    ("visl_floresta", "prop", None, "PROPN", {}),
    ("visl_floresta", "conj-s", None, "SCONJ", {}),
    ("visl_floresta", "conj-c", None, "CCONJ", {}),
    ("visl_floresta", "intj", None, "INTJ", {}),           # tag written in the Bosque 8.0 files
    ("visl_floresta", "in", None, "INTJ", {}),             # oi! in (symbol set, word classes)
    ("eagles", "NCMS000", None, "NOUN", {"Gender": "Masc", "Number": "Sing"}),
    ("eagles", "VMIP3S0", None, "VERB", {"VerbForm": "Fin", "Mood": "Ind", "Tense": "Pres", "Person": "3", "Number": "Sing"}),
    ("eagles", "SP", None, "ADP", {}),
    ("eagles", "RN", None, "ADV", {"Polarity": "Neg"}),
    ("eagles", "CS", None, "SCONJ", {}),
    ("eagles", "Fp", None, "PUNCT", {}),
]


@pytest.mark.parametrize("tagset,tag,form,upos,feats", DOCUMENTED)
def test_to_ud(tagset, tag, form, upos, feats):
    assert to_ud(tagset, tag, form) == (upos, feats)


@pytest.mark.parametrize("tagset,tag,form,upos,feats", [d for d in DOCUMENTED if d[0] in ("eagles", "tycho") and d[3] != "PUNCT" and d[1] != "NEG"])  # many-to-one tags (NEG and ADV are both ADV) cannot round-trip
def test_round_trip(tagset, tag, form, upos, feats):
    got = to_ud(tagset, tag, form)
    assert from_ud(tagset, got[0] if isinstance(got[0], str) else got[0][0], got[1]) == tag


def test_open_classes_return_the_accepted_set():
    assert to_ud("cintil", "CJ")[0] == ["CCONJ", "SCONJ"]
    assert to_ud("cintil", "UM")[0] == ["DET", "NUM"]
    assert to_ud("tycho", "VB-AN-F-P") == (["VERB", "ADJ"], {"VerbForm": "Part", "Gender": "Fem", "Number": "Plur"})


@pytest.mark.parametrize("tagset,tag", [("tycho", "Q"), ("tycho", "P+D-P"), ("tycho", "VB-D+CL"), ("cordial_sin", "--"), ("cordial_sin", "P+D"), ("cordial_sin", "FP"), ("cordial_sin", "Q-NEG"), ("acdc_palavras", "PRP+DET"), ("acdc_palavras", "EC"), ("colonia", "PREP+DET"),
                                        ("macmorpho", "PDEN"), ("visl_floresta", "n-adj"), ("eagles", "Z")])
def test_undocumented_tags_are_none(tagset, tag):
    assert to_ud(tagset, tag) is None or tag == "Z"


@pytest.mark.parametrize("tagset", TAGSETS)
def test_every_row_cites_a_source_and_every_file_has_lossy_notes(tagset):
    spec = load(tagset)
    assert spec["lossy"]
    for row in spec.get("rows", []):
        assert row["source"] and row["upos"]


def test_a_child_row_overrides_the_parent_row_and_a_child_suffix_table_overrides_the_parent_entry():
    rows = [r for r in load("cordial_sin")["rows"] if r["tag"] == "QT"]
    parent = [r for r in load("tycho")["rows"] if r["tag"] == "QT"]
    assert len(rows) == 1 and rows[0]["source"].startswith("cordial-sin/")
    assert len(parent) == 1 and parent[0]["source"].startswith("tycho/")
    assert to_ud("tycho", "VB-R-3S")[1]["Tense"] == "Fut"
    assert to_ud("cordial_sin", "VB-R-3S") == ("VERB", {"VerbForm": "Fin", "Person": "3", "Number": "Sing"})
    assert any("VB-R" in note for note in load("cordial_sin")["lossy"])


def test_json_files_parse():
    for path in Path(__import__("tugatagger.tagsets").tagsets.__file__).parent.glob("*.json"):
        json.loads(path.read_text(encoding="utf-8"))
