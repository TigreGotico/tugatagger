"""Noun or verb choice of the rules engine (issues #36 and #39)."""
import pytest

from tugatagger import TugaTagger

pytest.importorskip("tugamorph")


def tag_of(text, word):
    spans = TugaTagger(engine="rules").analyze(text)
    return [s.upos for s in spans if s.text == word][0]


@pytest.mark.parametrize("text,word", [
    ("a mulher disse", "mulher"),
    ("uma colher de sopa", "colher"),
    ("o lugar", "lugar"),
    ("este mar", "mar"),
    ("Ele quer este mar.", "mar"),
    ("este lugar", "lugar"),
    ("o elixir", "elixir"),
    ("o jantar está pronto", "jantar"),
    ("o poder", "poder"),
    ("o dever", "dever"),
    ("o comer", "comer"),
    ("o mar", "mar"),
])
def test_infinitive_shaped_word_after_a_determiner_is_a_noun(text, word):
    assert tag_of(text, word) == "NOUN"


@pytest.mark.parametrize("text,word", [
    ("vou comer", "comer"),
    ("para comer", "comer"),
    ("Ele está a comer", "comer"),
    ("Ela anda a correr", "correr"),
    ("Ele começou a chorar", "chorar"),
    ("Este vai comer.", "comer"),
    ("Ao chegar, ele riu.", "chegar"),
])
def test_infinitive_stays_a_verb(text, word):
    assert tag_of(text, word) == "VERB"


@pytest.mark.parametrize("text,word", [
    ("À noite jogo xadrez.", "jogo"),
    ("Quando acordo, tomo café.", "acordo"),
    ("Quando acordo, tomo café.", "tomo"),
    ("À noite gosto de ler.", "gosto"),
    ("Hoje almoço em casa.", "almoço"),
    ("Se começo cedo, acabo cedo.", "começo"),
    ("Se começo cedo, acabo cedo.", "acabo"),
])
def test_first_person_present_without_a_governor_is_a_verb(text, word):
    assert tag_of(text, word) == "VERB"


@pytest.mark.parametrize("text,word", [
    ("o jogo", "jogo"),
    ("um acordo", "acordo"),
    ("de acordo", "acordo"),
    ("o gosto", "gosto"),
    ("ao almoço", "almoço"),
    ("no começo", "começo"),
    ("Jogo de xadrez às nove.", "Jogo"),
    ("Bom jogo!", "jogo"),
])
def test_noun_homograph_stays_a_noun(text, word):
    assert tag_of(text, word) == "NOUN"
