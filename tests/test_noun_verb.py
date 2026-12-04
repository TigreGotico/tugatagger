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


@pytest.mark.parametrize("text,word", [
    ("Agora jogo limpo é raro.", "jogo"),
    ("Só gosto não chega.", "gosto"),
    ("Se acordo houver, assinamos.", "acordo"),
    ("De manhã almoço não há.", "almoço"),
    ("Hoje trabalho não falta.", "trabalho"),
    ("Nunca choro de criança me incomodou.", "choro"),
    ("Ontem almoço de empresa.", "almoço"),
    ("Sempre jogo limpo é raro.", "jogo"),
    ("Hoje gosto não basta.", "gosto"),
    ("Agora trabalho não falta.", "trabalho"),
    ("De tarde almoço não há.", "almoço"),
    ("Se acordo houver, saímos.", "acordo"),
    ("Nunca gosto de criança me incomodou.", "gosto"),
    ("Ontem jogo de xadrez.", "jogo"),
    ("Ontem trabalho não faltou.", "trabalho"),
    ("Anteontem almoço com a equipa.", "almoço"),
])
def test_bare_noun_subject_before_a_finite_verb_is_a_noun(text, word):
    assert tag_of(text, word) == "NOUN"


@pytest.mark.parametrize("text,word", [
    ("À noite jogo xadrez.", "jogo"),
    ("Quando acordo, tomo café.", "acordo"),
    ("À noite gosto de ler.", "gosto"),
    ("Hoje almoço em casa.", "almoço"),
    ("Se começo cedo, acabo cedo.", "começo"),
    ("Não jogo, não.", "jogo"),
    ("Hoje trabalho até tarde.", "trabalho"),
    ("Agora gosto de café.", "gosto"),
    ("Só jogo ao domingo.", "jogo"),
    ("Se acordo cedo, saio.", "acordo"),
    ("Quando acordo estou cansado.", "acordo"),
    ("Sempre jogo xadrez.", "jogo"),
    ("Hoje gosto de criança.", "gosto"),
    ("Agora trabalho em casa.", "trabalho"),
    ("De tarde almoço em casa.", "almoço"),
    ("Nunca choro, não.", "choro"),
])
def test_first_person_verb_without_a_following_finite_verb_stays_a_verb(text, word):
    assert tag_of(text, word) == "VERB"


@pytest.mark.parametrize("text,word", [
    ("Fui ao Porto.", "Porto"),
    ("O FC Porto ganhou.", "Porto"),
    ("Vivo no Porto há anos.", "Porto"),
])
def test_capitalised_ambiguous_word_mid_sentence_is_a_proper_noun(text, word):
    assert tag_of(text, word) == "PROPN"


@pytest.mark.parametrize("text,word", [
    ("O navio chegou ao porto.", "porto"),
    ("Porto de abrigo é o que procuro.", "Porto"),
    ("FUI AO PORTO.", "PORTO"),
])
def test_ambiguous_word_keeps_the_table_reading_when_not_capitalised_mid_sentence(text, word):
    assert tag_of(text, word) == "NOUN"


def test_sentence_initial_ambiguous_word_keeps_the_table_reading():
    assert tag_of("Forma o grupo agora.", "Forma") == "VERB"
