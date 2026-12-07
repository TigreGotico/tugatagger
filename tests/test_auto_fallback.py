"""The `auto` fallback chain (ONNX, Brill, rules) and the dummy tokenizer (issues #52 and #53)."""
import logging
import pickle
import sys

import pytest

import tugatagger
from tugatagger import TugaTagger

brill_postaggers = pytest.importorskip("brill_postaggers")

SENTENCES = [
    "O gato preto pulou o muro.",
    "Ela correu rapidamente.",
    "Lisboa é bonita.",
    "Ela canta bem.",
    "Eu falo muito e ele dá-lo.",
]


@pytest.fixture
def no_models(monkeypatch):
    monkeypatch.setattr(tugatagger, "DEFAULT_MODELS", [])


@pytest.mark.parametrize("sentence", SENTENCES)
def test_auto_without_onnx_model_tags_like_brill(no_models, sentence):
    assert TugaTagger("auto").tag(sentence) == TugaTagger("brill").tag(sentence)


def test_auto_brill_tags_differ_from_rules(no_models):
    # Brill and rules disagree on at least one of the sentences, so the Brill step is observable.
    assert [TugaTagger("auto").tag(s) for s in SENTENCES] != [TugaTagger("rules").tag(s) for s in SENTENCES]


@pytest.mark.parametrize("sentence", SENTENCES)
def test_auto_without_brill_tags_like_rules_silently(no_models, monkeypatch, caplog, sentence):
    monkeypatch.setitem(sys.modules, "brill_postaggers", None)
    with caplog.at_level(logging.WARNING, logger="tugatagger"):
        tagger = TugaTagger("auto")
    assert tagger.tag(sentence) == TugaTagger("rules").tag(sentence)
    assert not caplog.records


@pytest.mark.parametrize("error", [OSError("no file"), pickle.UnpicklingError("bad pickle"),
                                   EOFError("truncated"), AttributeError("moved class")])
def test_auto_with_corrupt_brill_uses_rules_with_one_warning(no_models, monkeypatch, caplog, error):
    def corrupt(name):
        raise error

    monkeypatch.setattr(brill_postaggers.BrillPostagger, "from_pretrained", corrupt)
    with caplog.at_level(logging.WARNING, logger="tugatagger"):
        tagger = TugaTagger("auto")
    assert [tagger.tag(s) for s in SENTENCES] == [TugaTagger("rules").tag(s) for s in SENTENCES]
    assert len(caplog.records) == 1
    assert "Brill" in caplog.records[0].getMessage()


@pytest.mark.parametrize("sentence, tokens", [
    ("O sofá.", ["O", "sofá", "."]),
    ("Olá!", ["Olá", "!"]),
    ("Sim, claro.", ["Sim", ",", "claro", "."]),
    ("Vamos?", ["Vamos", "?"]),
    ("Levo o guarda-chuva.", ["Levo", "o", "guarda-chuva", "."]),
    ("Não bebo d'água.", ["Não", "bebo", "d'água", "."]),
])
def test_dummy_splits_final_punctuation(sentence, tokens):
    assert [word for word, _ in TugaTagger("dummy").tag(sentence)] == tokens


def test_dummy_tags_final_stop_as_punct():
    assert TugaTagger("dummy").tag("O sofá.")[-1] == (".", "PUNCT")


def test_brill_works_without_nltk_tokenizer(no_models, monkeypatch):
    import nltk

    def missing(path):
        raise LookupError("punkt_tab not found")

    monkeypatch.setattr(nltk.data, "find", missing)
    for engine in ("brill", "auto"):
        tagger = TugaTagger(engine)
        assert tagger._brill is not None
        assert tagger.tag("O sofá é confortável.") == [
            ("O", "DET"), ("sofá", "NOUN"), ("é", "AUX"), ("confortável", "ADJ"), (".", "PUNCT")]


def test_brill_splits_clitics_and_contractions(no_models):
    # Surface tokens keep the tag of their first syntactic word: Vi VERB, de ADP, dei VERB.
    tagged = TugaTagger("brill").tag("Vi-o do muro, dei-lho.")
    assert [t for t in tagged if t[0] in ("Vi-o", "do", "dei-lho")] == [
        ("Vi-o", "VERB"), ("do", "ADP"), ("dei-lho", "VERB")]
