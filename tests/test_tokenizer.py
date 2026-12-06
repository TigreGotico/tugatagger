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


# Issue 55, row 9: a stop does not join a capitalised word.
@pytest.mark.parametrize("text, tokens", [
    ("Fim.Início", ["Fim", ".", "Início"]),
    ("eu vi.Ele", ["eu", "vi", ".", "Ele"]),
    ("D.Maria", ["D", ".", "Maria"]),
    ("Ela canta... e -- foi!! ?!", ["Ela", "canta", "...", "e", "--", "foi", "!!", "?", "!"]),
    ("isto '' e ** fim", ["isto", "''", "e", "**", "fim"]),
])
def test_issue_55_tokens(text, tokens):
    assert [m.group() for m in tokenize(text)] == tokens


# Issue 55, row 10. The macmorpho gold keeps "((" and "))" as one token each, so the
# repeat rule still joins brackets. The row stays open until the gold decides it.
@pytest.mark.xfail(strict=True, reason="issue 55 row 10: macmorpho gold joins '((' and '))'")
def test_issue_55_each_bracket_is_one_token():
    assert [m.group() for m in tokenize("(a (b))")] == ["(", "a", "(", "b", ")", ")"]


# Issue 55, row 9: the dotted forms that must keep their tokens.
@pytest.mark.parametrize("text, tokens", [
    ("S.A.", ["S.A."]),
    ("E.U.A.", ["E.U.A."]),
    ("a.C.", ["a.C."]),
    ("p.ex.", ["p.ex."]),
    ("www.exemplo.pt", ["www.exemplo.pt"]),
    ("3.5", ["3.5"]),
    ("1.000,50", ["1.000,50"]),
    ("v1.2.3", ["v", "1.2.3"]),
    ("ficheiro.txt", ["ficheiro", ".", "txt"]),
    ("Sr.", ["Sr."]),
    ("n.º", ["n.º"]),
    ("Sul.jpg", ["Sul.jpg"]),
])
def test_issue_55_dotted_forms_keep_their_tokens(text, tokens):
    assert [m.group() for m in tokenize(text)] == tokens


# Issue 55, rows 12 and 13. The URL tag is SYM: 218 of the 222 URL tokens of the cached UD treebanks.
@pytest.mark.parametrize("engine, sentence, word, upos", [
    ("rules", "a -- b", "--", "PUNCT"),
    ("rules", "Veja http://exemplo.pt/a agora.", "http://exemplo.pt/a", "SYM"),
    ("dummy", "Veja http://exemplo.pt/a agora.", "http://exemplo.pt/a", "SYM"),
    ("dummy", "Far-se-á tudo.", "Far-se-á", "VERB"),
])
def test_issue_55_tags(engine, sentence, word, upos):
    assert dict(TugaTagger(engine).tag(sentence))[word] == upos
