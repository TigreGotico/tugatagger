"""The `auto` fallback to the rules engine and the dummy tokenizer (issues #52 and #53)."""
import importlib.util

import pytest

from tugatagger import TugaTagger

SENTENCES = [
    "O gato preto pulou o muro.",
    "Ela correu rapidamente.",
    "Lisboa é bonita.",
    "Ela canta bem.",
    "Eu falo muito e ele dá-lo.",
]

needs_no_trained_backend = pytest.mark.skipif(
    any(importlib.util.find_spec(m) for m in ("spacy", "brill_postaggers")),
    reason="a trained backend is importable, so auto does not fall back",
)


@needs_no_trained_backend
@pytest.mark.parametrize("sentence", SENTENCES)
def test_auto_without_trained_backend_tags_like_rules(sentence):
    assert TugaTagger("auto").tag(sentence) == TugaTagger("rules").tag(sentence)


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
