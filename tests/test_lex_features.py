"""The `lex-v1` feature spec: fixture, slot values, class sources and the refusal without tugalex."""
import builtins
import json
import logging
import sys
import zlib
from importlib.metadata import version
from pathlib import Path

import pytest

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("tugamorph")
pytest.importorskip("tugalex")

from tugatagger import TugaTagger  # noqa: E402
from tugatagger import features  # noqa: E402
from tugatagger.features import LEX_V1_SLOTS, MORPH_V1_SLOTS, lex_v1, morph_v1  # noqa: E402

from test_onnx import DIM, LABELS, build_model  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "lex_v1.json"


def crc(feature: str, dim: int) -> int:
    return zlib.crc32(feature.encode("utf-8")) % dim


def test_lex_v1_matches_fixture():
    fixture = json.loads(FIXTURE.read_text())
    assert len(fixture["sentences"]) == 3
    for row in fixture["sentences"]:
        assert lex_v1(row["tokens"], fixture["dim"]).tolist() == row["ids"]


def test_lex_v1_starts_with_morph_v1():
    tokens = "Ela vai para casa de Lisboa .".split()
    ids = lex_v1(tokens, DIM)
    assert ids.shape == (len(tokens), LEX_V1_SLOTS)
    assert (ids[:, :MORPH_V1_SLOTS] == morph_v1(tokens, DIM)).all()


def test_lex_v1_slot_values():
    # The classes are written out here, not read from the code under test: "para" is ADP|VERB in
    # data/ambiguous_pos.json, "casa" is a listed noun, "Lisboa" a toponym, "vai" is not in the lexicon.
    tokens = ["vai", "para", "casa", "de", "Lisboa"]
    ids = lex_v1(tokens, 2 ** 32)
    i = 2  # "casa"
    expected = ["lex-2=none", "lex-1=ADP|VERB", "lex0=NOUN", "lex+1=none", "lex+2=PROPN",
                "lex0,+1=NOUN,none", "lex-1,0=ADP|VERB,NOUN"]
    assert ids[i, MORPH_V1_SLOTS:].tolist() == [crc(f, 2 ** 32) for f in expected]


def test_lex_v1_pads_the_sentence_edges():
    ids = lex_v1(["para"], 2 ** 32)
    expected = ["lex-2=<s2>", "lex-1=<s1>", "lex0=ADP|VERB", "lex+1=</s1>", "lex+2=</s2>",
                "lex0,+1=ADP|VERB,</s1>", "lex-1,0=<s1>,ADP|VERB"]
    assert ids[0, MORPH_V1_SLOTS:].tolist() == [crc(f, 2 ** 32) for f in expected]


@pytest.mark.parametrize("word, expected", [
    ("para", "ADP|VERB"), ("pelo", "ADP|NOUN|VERB"), ("casa", "NOUN"), ("lisboa", "PROPN"),
    ("correr", "VERB"), ("corrida", "NOUN"), ("xptoqz", "none"), ("de", "none")])
def test_lex_class_comes_from_the_lexicon(word, expected):
    assert features._lex_class(word) == expected


def test_lex_class_ignores_the_treebanks():
    from tugatagger._data import AMBIGUOUS_POS
    sources = {row["source"] for row in json.loads(
        (Path(features.__file__).parent / "data" / "ambiguous_pos.json").read_text()).values()}
    assert all(s.startswith("tugalex ") for s in sources)
    assert set(AMBIGUOUS_POS) >= {"para", "pelo"}


@pytest.mark.parametrize("tokens", [[], ["a"], ["xptoqz", "@@", "Lisboa"]])
def test_slot_count_is_constant(tokens):
    assert lex_v1(tokens, DIM).shape == (len(tokens), LEX_V1_SLOTS)


def _block_import(monkeypatch, module):
    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name == module:
            raise ImportError(f"No module named '{module}'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)


@pytest.mark.parametrize("tokens", [[], ["para", "casa"]])
def test_lex_v1_is_refused_without_tugalex(monkeypatch, tokens):
    features._lexicon.cache_clear()
    _block_import(monkeypatch, "tugalex")
    try:
        with pytest.raises(ImportError, match="tugalex"):
            lex_v1(tokens, DIM)
    finally:
        features._lexicon.cache_clear()


def test_lex_v1_model_does_not_load_without_tugalex(tmp_path, monkeypatch, caplog):
    import numpy as np
    weights = np.random.default_rng(5).normal(size=(DIM, len(LABELS))).astype(np.float32)
    path = build_model(tmp_path / "lex", weights, "lex-v1",
                       {"tugamorph": version("tugamorph"), "tugalex": version("tugalex")})
    assert TugaTagger("onnx", model=str(path)).tag("O gato corre.")
    monkeypatch.setitem(sys.modules, "brill_postaggers", None)
    features._lexicon.cache_clear()
    _block_import(monkeypatch, "tugalex")
    try:
        with pytest.raises(ImportError):
            TugaTagger("onnx", model=str(path))
        with caplog.at_level(logging.WARNING, logger="tugatagger"):
            auto = TugaTagger("auto", model=str(path))
        assert auto._onnx is None
    finally:
        features._lexicon.cache_clear()
