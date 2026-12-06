"""Syntactic-word split of surface tokens: the ONNX model trained on UD words, never on "do" or "Vi-o"."""
import json
import zlib

import numpy as np
import pytest

from tugatagger._data import _CONTRACTIONS
from tugatagger.span import split_words

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from benchmarks.datasets import parse_conllu_surface  # noqa: E402
from tugatagger.onnx_engine import OnnxTagger  # noqa: E402

LABELS = ["X", "ADP", "DET", "VERB", "PRON"]
DIM = 100003


@pytest.mark.parametrize("token, words", [
    ("do", ["de", "o"]), ("ao", ["a", "o"]), ("à", ["a", "a"]), ("num", ["em", "um"]),
    ("pela", ["por", "a"]), ("na", ["em", "a"]), ("dele", ["de", "ele"]), ("disso", ["de", "isso"]),
    ("daquele", ["de", "aquele"]), ("nele", ["em", "ele"]),
    ("Do", ["De", "o"]), ("DO", ["DE", "O"]), ("À", ["A", "a"]),
    ("Vi-o", ["Vi", "o"]), ("dei-lho", ["dei", "lhe", "o"]), ("dá-mo", ["dá", "me", "o"]),
    ("pô-la", ["pôr", "la"]), ("expô-la", ["expor", "la"]), ("compô-lo", ["compor", "lo"]),
    ("fazê-lo", ["fazer", "lo"]), ("dá-lo", ["dá", "lo"]), ("disse-me", ["disse", "me"]),
    ("assegurando-se-lhes", ["assegurando", "se", "lhes"]),
    ("nos", ["nos"]), ("guarda-chuva", ["guarda-chuva"]), ("far-se-á", ["far-se-á"]),
    ("-lo", ["-lo"]), ("casa", ["casa"]), ("Lisboa", ["Lisboa"]),
])
def test_split_words(token, words):
    assert split_words(token) == words


def test_every_rules_contraction_has_a_split():
    assert all(len(split_words(word)) == 2 for word in _CONTRACTIONS)


def _row(feature):
    return zlib.crc32(feature.encode("utf-8")) % DIM


@pytest.fixture
def model_dir(tmp_path):
    """A model that tags by the word itself: de, em, por and a ADP, o DET, vi and dei VERB, lhe PRON; else X."""
    weights = np.zeros((DIM, len(LABELS)), np.float32)
    for word, label in {"de": "ADP", "em": "ADP", "por": "ADP", "a": "ADP", "o": "DET",
                        "vi": "VERB", "dei": "VERB", "lhe": "PRON"}.items():
        weights[_row(f"w0={word}"), LABELS.index(label)] += 5
    graph = helper.make_graph(
        [helper.make_node("Gather", ["W", "features"], ["rows"], axis=0),
         helper.make_node("ReduceSum", ["rows", "axes"], ["logits"], keepdims=0)],
        "word_lookup",
        [helper.make_tensor_value_info("features", TensorProto.INT64, [None, None])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [None, len(LABELS)])],
        [numpy_helper.from_array(weights, "W"), numpy_helper.from_array(np.array([1], np.int64), "axes")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(tmp_path / "model.onnx"))
    (tmp_path / "tagger.json").write_text(json.dumps({
        "labels": LABELS, "features": {"name": "window-v1", "params": {"dim": DIM}},
        "trained_on": {"dataset": "none", "split": "none", "seed": 0}, "metrics": {}, "data_terms": "none"}))
    return tmp_path


def test_contraction_takes_the_tag_of_its_first_word(model_dir):
    tags = OnnxTagger.load(str(model_dir)).tag("Ele foi do Porto ao Rio pela estrada num instante na rua.")
    assert dict(tags) == {"Ele": "X", "foi": "X", "do": "ADP", "Porto": "X", "ao": "ADP", "Rio": "X",
                          "pela": "ADP", "estrada": "X", "num": "ADP", "instante": "X", "na": "ADP",
                          "rua": "X", ".": "X"}


def test_enclitic_verb_takes_the_tag_of_the_verb(model_dir):
    tagger = OnnxTagger.load(str(model_dir))
    assert tagger.tag("Vi-o na praça e dei-lho num instante.")[:2] == [("Vi-o", "VERB"), ("na", "ADP")]
    assert dict(tagger.tag("dei-lho"))["dei-lho"] == "VERB"


def test_one_pair_per_surface_token(model_dir):
    sentence = "Vi-o na praça e dei-lho num instante."
    assert [w for w, _ in OnnxTagger.load(str(model_dir)).tag(sentence)] == [
        "Vi-o", "na", "praça", "e", "dei-lho", "num", "instante", "."]


def test_parse_conllu_surface_keeps_multiword_tokens():
    conllu = (
        "# text = Foi do Porto.\n"
        "1\tFoi\tser\tAUX\t_\t_\t0\troot\t_\t_\n"
        "2-3\tdo\t_\t_\t_\t_\t_\t_\t_\t_\n"
        "2\tde\tde\tADP\t_\t_\t4\tcase\t_\t_\n"
        "3\to\to\tDET\t_\t_\t4\tdet\t_\t_\n"
        "4\tPorto\tPorto\tPROPN\t_\t_\t1\tobl\t_\t_\n"
        "5\t.\t.\tPUNCT\t_\t_\t1\tpunct\t_\t_\n\n")
    [sent] = parse_conllu_surface(conllu.splitlines(keepends=True))
    assert sent.text == "Foi do Porto."
    assert sent.tokens == [("Foi", "AUX"), ("do", "ADP"), ("Porto", "PROPN"), (".", "PUNCT")]


@pytest.mark.xfail(strict=True, reason="the split ignores context")
@pytest.mark.parametrize("token, words", [
    ("consigo", ["consigo"]),  # "não consigo": the verb conseguir, not com + si
    ("Deste", ["Deste"]),  # "Deste-me": the verb dar
    ("pelo", ["pelo"]),  # "o pelo do gato": the noun
    ("trá-lo", ["trá", "lo"]),  # finite "traz", read as the infinitive "trar"
])
def test_split_is_context_free(token, words):
    assert split_words(token) == words
