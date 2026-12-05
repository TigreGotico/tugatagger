"""`tokenize` against the surface tokens of UD Portuguese r2.19 test sentences (issue #55).

Each case is a substring of the `# text` line of the cited sentence, and the expected
list is the gold surface tokens of that substring (a multiword token counts as one).
"""
import itertools

import pytest

from tugatagger import TugaTagger
from tugatagger.span import tokenize

CASES = {
    # letter(s) + full stop, repeated
    "pud-w01010046": ("Em 833 a.C. este tornou-se o estado",
                      ["Em", "833", "a.C.", "este", "tornou-se", "o", "estado"]),
    "cintil-35523": ("a francesa Aerospatiale S.A.", ["a", "francesa", "Aerospatiale", "S.A."]),
    # one capital letter + full stop before a word
    "alienista-SENT0303": ("em que D. Evarista pôs", ["em", "que", "D.", "Evarista", "pôs"]),
    # abbreviations of the data file
    "pud-n01010042": ("disse o Sr. Panvalkar, em que",
                      ["disse", "o", "Sr.", "Panvalkar", ",", "em", "que"]),
    "alienista-SENT0035": ("porque o Dr. Bacamarte não arranja nada.",
                           ["porque", "o", "Dr.", "Bacamarte", "não", "arranja", "nada", "."]),
    "portjur-JURLDA_DOC001_SENT0199": ("do art. 99 deverá", ["do", "art.", "99", "deverá"]),
    "petrogold-119-20141209-TESEMSC_0-16": ("(Rosa et al., 2006).",
                                            ["(", "Rosa", "et", "al.", ",", "2006", ")", "."]),
    "alienista-SENT0390": ("nas lojas, etc. .", ["nas", "lojas", ",", "etc.", "."]),
    # digits with an inner separator
    "pud-n01099035": ("(6:30 - 10:00):", ["(", "6:30", "-", "10:00", ")", ":"]),
    "porttinari-FOLHA_DOC001158_SENT015": ("De 5/10 a 17/12.", ["De", "5/10", "a", "17/12", "."]),
    "gsd-test-s859": ("R $ 4.365,88 e", ["R", "$", "4.365,88", "e"]),
    # addresses
    "gsd-test-s22": ("Acesse: www.revitechpisos.com.br e encontre",
                     ["Acesse", ":", "www.revitechpisos.com.br", "e", "encontre"]),
    "gsd-test-s140": ("Eddie Carson http://www.cmgww.com/stars/baker/about/biography.html.",
                      ["Eddie", "Carson", "http://www.cmgww.com/stars/baker/about/biography.html", "."]),
    "dantestocks-dante_01_443024919610531840l": (
        "em contato: centraltrader@hotmail.com.",
        ["em", "contato", ":", "centraltrader@hotmail.com", "."]),
    # repeated punctuation, hyphen and apostrophe words
    "bosque-CF756-1": ("Giovane -- Normalmente.", ["Giovane", "--", "Normalmente", "."]),
    "pprincipe-PPRINCE_S1310_1310a": ("num pouquinho d'água...", ["num", "pouquinho", "d'água", "..."]),
    "bosque-CP771-4": ("Cluett (guarda-redes),", ["Cluett", "(", "guarda-redes", ")", ","]),
}


@pytest.mark.parametrize("text, tokens", CASES.values(), ids=CASES.keys())
def test_tokens_follow_the_ud_gold(text, tokens):
    assert [m.group() for m in tokenize(text)] == tokens


def test_offsets_slice_the_input_for_200_sentences():
    texts = [text for text, _ in CASES.values()]
    sentences = [f"{a} {b}" for a, b in itertools.permutations(texts, 2)][:200]
    assert len(sentences) == 200
    for sentence in sentences:
        for m in tokenize(sentence):
            assert sentence[m.start():m.end()] == m.group()


# Gold UPOS: pud n01066068 (e-mail), bosque CP771-4 (guarda-redes).
@pytest.mark.parametrize("sentence, word, upos", [
    ("Correspondendo com Woods por e-mail, eu tentei.", "e-mail", "NOUN"),
    ("Os outros internacionais são Cluett (guarda-redes).", "guarda-redes", "NOUN"),
    ("Custou 3,5 euros.", "3,5", "NUM"),
    ("Às 10:30 saiu.", "10:30", "NUM"),
])
def test_dummy_tags_joined_tokens(sentence, word, upos):
    assert dict(TugaTagger("dummy").tag(sentence))[word] == upos
