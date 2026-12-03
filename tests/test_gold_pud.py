"""Per-token UPOS values against UD pt_pud gold, for the engines CI installs.

The gold is independent of the tagger. A token an engine gets wrong is a strict
xfail, so a fix turns the test into an XPASS failure and the mark must go.
"""
import importlib.util

import pytest

from gold_pud import GOLD, WRONG
from tugatagger import TugaTagger

ENGINES = ("dummy", "lexicon", "brill", "rules")


# The expected-wrong tables were recorded with these packages installed.
BACKENDS = {
    "dummy": ["tugamorph"],
    "lexicon": ["tugalex", "tugamorph"],
    "brill": ["brill_postaggers"],
    "rules": ["tugalex", "tugamorph"],
}


def _need(engine):
    for module in BACKENDS[engine]:
        pytest.importorskip(module)


@pytest.fixture(scope="module")
def taggers():
    return {engine: TugaTagger(engine=engine) for engine in ENGINES
            if all(importlib.util.find_spec(m) for m in BACKENDS[engine])}


@pytest.fixture(scope="module")
def tagged(taggers):
    return {
        engine: [tagger.tag(" ".join(w for w, _ in tokens)) for _, tokens in GOLD]
        for engine, tagger in taggers.items()
    }


def _cases():
    for engine in ENGINES:
        for si, (sent_id, tokens) in enumerate(GOLD):
            for ti, (form, upos) in enumerate(tokens):
                marks = []
                if (si, ti) in WRONG[engine]:
                    got = WRONG[engine][(si, ti)]
                    marks.append(pytest.mark.xfail(
                        strict=True,
                        reason=f"{engine} tags {form!r} {got}, gold {upos}"))
                yield pytest.param(engine, si, ti, upos, marks=marks,
                                   id=f"{engine}-{sent_id}-{ti}-{form}")


@pytest.mark.parametrize("engine,si,ti,upos", list(_cases()))
def test_token_upos(engine, si, ti, upos, request):
    _need(engine)
    tagged = request.getfixturevalue("tagged")
    assert tagged[engine][si][ti][1] == upos


@pytest.mark.parametrize("engine", ENGINES)
def test_one_tag_per_gold_token(engine, request):
    _need(engine)
    tagged = request.getfixturevalue("tagged")
    for (sent_id, tokens), out in zip(GOLD, tagged[engine]):
        assert [w.lower() for w, _ in out] == [w.lower() for w, _ in tokens], sent_id


def test_auto_engine_uses_brill_first():
    pytest.importorskip("brill_postaggers")
    assert TugaTagger(engine="auto").tag("Não o chamo de besta levemente .") == \
        TugaTagger(engine="brill").tag("Não o chamo de besta levemente .")


def test_auto_falls_back_to_dummy_without_backends():
    tagger = TugaTagger(engine="dummy")
    tagger.engine = "auto"
    assert tagger.tag("O gato dorme") == TugaTagger.tag_dummy("O gato dorme")
