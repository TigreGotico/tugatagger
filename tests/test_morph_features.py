"""The `morph-v1` feature spec: fixture, slot count, tugamorph fallback and version check."""
import builtins
import json
import logging
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("tugamorph")

import tugatagger  # noqa: E402
from tugatagger import TugaTagger  # noqa: E402
from tugatagger import features  # noqa: E402
from tugatagger.features import MORPH_V1_SLOTS, WINDOW_V1_SLOTS, morph_v1, window_v1  # noqa: E402

from test_onnx import DIM, LABELS, SENTENCES, build_model  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "morph_v1.json"
TUGAMORPH = version("tugamorph")


@pytest.fixture
def weights():
    return np.random.default_rng(11).normal(size=(DIM, len(LABELS))).astype(np.float32)


@pytest.fixture
def morph_dir(tmp_path, weights):
    return build_model(tmp_path / "morph", weights, "morph-v1", {"tugamorph": TUGAMORPH})


def test_morph_v1_matches_fixture():
    fixture = json.loads(FIXTURE.read_text())
    assert len(fixture["sentences"]) == len(SENTENCES)
    for row in fixture["sentences"]:
        tokens = [word for word, _ in TugaTagger("rules").tag(row["text"])]
        assert tokens == row["tokens"]
        assert morph_v1(tokens, fixture["dim"]).tolist() == row["ids"]


@pytest.mark.parametrize("tokens", [[], ["a"], ["xptoqz", "@@", "Lisboa"], "O gato preto pulou o muro .".split()])
def test_slot_count_is_constant(tokens):
    assert window_v1(tokens, DIM).shape == (len(tokens), WINDOW_V1_SLOTS)
    assert morph_v1(tokens, DIM).shape == (len(tokens), MORPH_V1_SLOTS)


def test_morph_v1_starts_with_window_v1():
    tokens = "O gato preto pulou o muro .".split()
    assert (morph_v1(tokens, DIM)[:, :WINDOW_V1_SLOTS] == window_v1(tokens, DIM)).all()


def test_morph_v1_w0_candidates():
    # CRC-32 of b"m0=NOUN|VERB": printf 'm0=NOUN|VERB' | gzip -c | tail -c8 | od -An -tx4 -N4
    assert morph_v1(["pulou"], 2 ** 32)[0, WINDOW_V1_SLOTS + 1] == 0x6E574134


@pytest.mark.parametrize("sentence", SENTENCES)
def test_onnx_on_morph_v1(morph_dir, weights, sentence, caplog):
    with caplog.at_level(logging.WARNING, logger="tugatagger"):
        tagger = TugaTagger("onnx", model=str(morph_dir))
    assert not caplog.records
    tokens = [word for word, _ in TugaTagger("rules").tag(sentence)]
    expected = [LABELS[k] for k in weights[morph_v1(tokens, DIM)].sum(axis=1).argmax(axis=1)]
    assert tagger.tag(sentence) == list(zip(tokens, expected))


def _block_import(monkeypatch, module):
    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name == module:
            raise ImportError(f"No module named '{module}'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)


def test_auto_without_tugamorph_uses_rules(caplog, monkeypatch, morph_dir):
    monkeypatch.setitem(sys.modules, "brill_postaggers", None)
    tagger = TugaTagger("rules")  # the rules engine loads its own tugamorph before the patch
    features._analyzer.cache_clear()
    _block_import(monkeypatch, "tugamorph")
    try:
        with caplog.at_level(logging.WARNING, logger="tugatagger"):
            auto = TugaTagger("auto", model=str(morph_dir))
        assert auto._onnx is None
        assert [auto.tag(s) for s in SENTENCES] == [tagger.tag(s) for s in SENTENCES]
        assert len(caplog.records) == 1
        assert "tugamorph" in caplog.records[0].getMessage()
    finally:
        features._analyzer.cache_clear()


def test_tugamorph_version_mismatch_warns_once(caplog, tmp_path, weights):
    path = build_model(tmp_path / "old", weights, "morph-v1", {"tugamorph": "0.0.1"})
    with caplog.at_level(logging.WARNING, logger="tugatagger"):
        TugaTagger("onnx", model=str(path)).tag(SENTENCES[0])
    assert len(caplog.records) == 1
    assert "tugamorph 0.0.1" in caplog.records[0].getMessage()


def test_ids_do_not_depend_on_hash_seed():
    code = ("from tugatagger.features import morph_v1; "
            "print(morph_v1('O gato preto pulou o muro .'.split(), 262144).tolist())")
    out = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                          env={**os.environ, "PYTHONHASHSEED": seed}).stdout for seed in ("0", "1", "4242")}
    assert len(out) == 1


@pytest.fixture
def chain(monkeypatch, morph_dir, tmp_path):
    window_dir = build_model(tmp_path / "window", np.random.default_rng(3).normal(
        size=(DIM, len(LABELS))).astype(np.float32))
    monkeypatch.setattr(tugatagger, "DEFAULT_MODELS", [(str(morph_dir), None), (str(window_dir), None)])
    return morph_dir, window_dir


def _onnx_spec(tagger):
    return tagger._onnx.config["features"]["name"]


def test_chain_uses_morph_model(chain, caplog):
    with caplog.at_level(logging.DEBUG, logger="tugatagger"):
        tagger = TugaTagger("auto")
    assert _onnx_spec(tagger) == "morph-v1"
    assert tagger.tag(SENTENCES[0]) == TugaTagger("onnx", model=str(chain[0])).tag(SENTENCES[0])
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_chain_without_tugamorph_uses_window_model(chain, caplog, monkeypatch):
    expected = TugaTagger("onnx", model=str(chain[1])).tag(SENTENCES[0])
    features._analyzer.cache_clear()
    _block_import(monkeypatch, "tugamorph")
    try:
        with caplog.at_level(logging.DEBUG, logger="tugatagger"):
            tagger = TugaTagger("auto")
        assert _onnx_spec(tagger) == "window-v1"
        assert tagger.tag(SENTENCES[0]) == expected
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert any("tugamorph" in r.getMessage() for r in caplog.records)
    finally:
        features._analyzer.cache_clear()


def test_chain_without_onnxruntime_uses_rules(chain, caplog, monkeypatch):
    monkeypatch.setitem(sys.modules, "brill_postaggers", None)
    monkeypatch.delitem(sys.modules, "tugatagger.onnx_engine")
    _block_import(monkeypatch, "onnxruntime")
    with caplog.at_level(logging.WARNING, logger="tugatagger"):
        tagger = TugaTagger("auto")
    assert tagger._onnx is None
    assert [tagger.tag(s) for s in SENTENCES] == [TugaTagger("rules").tag(s) for s in SENTENCES]
    assert not caplog.records


def test_chain_broken_morph_model_warns_and_uses_window(chain, caplog):
    (chain[0] / "model.onnx").write_bytes(b"not a model")
    with caplog.at_level(logging.WARNING, logger="tugatagger"):
        tagger = TugaTagger("auto")
    assert _onnx_spec(tagger) == "window-v1"
    assert len(caplog.records) == 1


def test_empty_chain_uses_rules(monkeypatch, caplog):
    monkeypatch.setattr(tugatagger, "DEFAULT_MODELS", [])
    with caplog.at_level(logging.WARNING, logger="tugatagger"):
        tagger = TugaTagger("auto")
    assert tagger._onnx is None
    assert not caplog.records
