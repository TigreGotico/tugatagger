"""The `onnx` engine, the `window-v1` feature spec and the `auto` fallback to rules."""
import builtins
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

import tugatagger  # noqa: E402
from tugatagger import TugaTagger  # noqa: E402
from tugatagger.features import window_v1  # noqa: E402
from tugatagger.onnx_engine import OnnxTagger  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "window_v1.json"
LABELS = ["NOUN", "VERB", "DET", "PUNCT", "ADJ"]
DIM = 97
SENTENCES = [
    "O gato preto pulou o muro.",
    "Ela correu rapidamente.",
    "Lisboa é bonita.",
    "Em 2024, o guarda-chuva custou 12 euros!",
]


def build_model(path: Path, weights: np.ndarray, spec: str = "window-v1", features_extra: dict = None) -> Path:
    """features int64 [n, slots] -> Gather rows of `weights` -> sum over slots -> logits [n, labels]."""
    graph = helper.make_graph(
        [helper.make_node("Gather", ["W", "features"], ["rows"], axis=0),
         helper.make_node("ReduceSum", ["rows", "axes"], ["logits"], keepdims=0)],
        "window_linear",
        [helper.make_tensor_value_info("features", TensorProto.INT64, [None, None])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [None, weights.shape[1]])],
        [numpy_helper.from_array(weights, "W"), numpy_helper.from_array(np.array([1], np.int64), "axes")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    path.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path / "model.onnx"))
    (path / "tagger.json").write_text(json.dumps({
        "labels": LABELS,
        "features": {"name": spec, "params": {"dim": DIM}, **(features_extra or {})},
        "trained_on": {"dataset": "none", "split": "none", "seed": 0},
        "metrics": {},
        "data_terms": "test model, no data",
    }))
    return path


@pytest.fixture
def weights():
    return np.random.default_rng(7).normal(size=(DIM, len(LABELS))).astype(np.float32)


@pytest.fixture
def model_dir(tmp_path, weights):
    return build_model(tmp_path / "model", weights)


@pytest.mark.parametrize("sentence", SENTENCES)
def test_onnx_equals_numpy(model_dir, weights, sentence):
    tokens = [word for word, _ in TugaTagger("rules").tag(sentence)]
    ids = window_v1(tokens, DIM)
    expected = [LABELS[k] for k in weights[ids].sum(axis=1).argmax(axis=1)]
    assert TugaTagger("onnx", model=str(model_dir)).tag(sentence) == list(zip(tokens, expected))


def test_onnx_tokens_match_rules(model_dir):
    sentence = "Não bebo d'água, levo o guarda-chuva."
    assert ([w for w, _ in OnnxTagger.load(str(model_dir)).tag(sentence)]
            == [w for w, _ in TugaTagger("rules").tag(sentence)])


def test_window_v1_matches_fixture():
    fixture = json.loads(FIXTURE.read_text())
    assert len(fixture["sentences"]) == len(SENTENCES)
    for row in fixture["sentences"]:
        tokens = [word for word, _ in TugaTagger("rules").tag(row["text"])]
        assert tokens == row["tokens"]
        assert window_v1(tokens, fixture["dim"]).tolist() == row["ids"]


def test_window_v1_hash_is_crc32():
    # CRC-32 of b"w0=gato" from the gzip trailer: printf 'w0=gato' | gzip -c | tail -c8 | od -An -tx4 -N4
    assert window_v1(["gato"], 2 ** 32)[0, 3] == 0x90D2E4D7


def test_unknown_feature_spec_refused(tmp_path, weights):
    path = build_model(tmp_path / "bad", weights, spec="window-v0")
    with pytest.raises(ValueError, match="Unknown feature spec 'window-v0'"):
        OnnxTagger.load(str(path))


@pytest.fixture(autouse=True)
def no_brill(monkeypatch):
    """Without Brill, the `auto` fallback after a failed model is the rules engine."""
    monkeypatch.setitem(sys.modules, "brill_postaggers", None)


def test_auto_loads_onnx_model(model_dir, caplog):
    with caplog.at_level(logging.WARNING, logger="tugatagger"):
        tagger = TugaTagger("auto", model=str(model_dir))
    assert not caplog.records
    assert tagger.tag(SENTENCES[0]) == TugaTagger("onnx", model=str(model_dir)).tag(SENTENCES[0])


def _assert_rules_with_one_warning(caplog, **kwargs):
    with caplog.at_level(logging.WARNING, logger="tugatagger"):
        tagger = TugaTagger("auto", **kwargs)
        tags = [tagger.tag(s) for s in SENTENCES]
    assert tags == [TugaTagger("rules").tag(s) for s in SENTENCES]
    assert len(caplog.records) == 1
    assert "'rules' engine" in caplog.records[0].getMessage()


def test_auto_without_default_model_uses_rules_silently(caplog, monkeypatch):
    monkeypatch.setattr(tugatagger, "DEFAULT_MODELS", [])
    with caplog.at_level(logging.WARNING, logger="tugatagger"):
        tagger = TugaTagger("auto")
    assert [tagger.tag(s) for s in SENTENCES] == [TugaTagger("rules").tag(s) for s in SENTENCES]
    assert not caplog.records


def test_auto_with_corrupt_model_uses_rules(caplog, model_dir):
    (model_dir / "model.onnx").write_bytes(b"not a model")
    _assert_rules_with_one_warning(caplog, model=str(model_dir))


def test_auto_with_bad_tagger_json_uses_rules(caplog, model_dir):
    (model_dir / "tagger.json").write_text("{")
    _assert_rules_with_one_warning(caplog, model=str(model_dir))


def test_auto_with_missing_model_file_uses_rules(caplog, model_dir):
    (model_dir / "model.onnx").unlink()
    _assert_rules_with_one_warning(caplog, model=str(model_dir))


def test_auto_with_missing_model_uses_rules(caplog, tmp_path):
    _assert_rules_with_one_warning(caplog, model=str(tmp_path / "missing"))


def test_auto_with_bad_feature_spec_uses_rules(caplog, tmp_path, weights):
    _assert_rules_with_one_warning(caplog, model=str(build_model(tmp_path / "bad", weights, "chars-v9")))


def test_auto_without_onnxruntime_uses_rules(caplog, monkeypatch, model_dir):
    real_import = builtins.__import__

    def no_onnxruntime(name, *args, **kwargs):
        if name == "onnxruntime":
            raise ImportError("No module named 'onnxruntime'")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "tugatagger.onnx_engine")
    monkeypatch.setattr(builtins, "__import__", no_onnxruntime)
    _assert_rules_with_one_warning(caplog, model=str(model_dir))


def test_auto_offline_uses_rules(caplog, monkeypatch):
    import huggingface_hub.constants
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setattr(tugatagger, "DEFAULT_MODELS", [("TigreGotico/no-such-tugatagger-model", "0" * 40)])
    _assert_rules_with_one_warning(caplog)


def test_auto_with_bad_feature_params_uses_rules(caplog, model_dir):
    # Issue #66 item 3: the load step runs the spec, so a bad params key fails at load.
    config = json.loads((model_dir / "tagger.json").read_text())
    config["features"]["params"] = {"dimm": DIM}
    (model_dir / "tagger.json").write_text(json.dumps(config))
    _assert_rules_with_one_warning(caplog, model=str(model_dir))


def test_auto_with_onnx_model_never_loads_brill(model_dir, monkeypatch):
    monkeypatch.undo()  # drop the no_brill block: Brill is installed, but it must stay unloaded

    def fail(name):
        raise AssertionError("Brill loaded")

    import brill_postaggers
    monkeypatch.setattr(brill_postaggers.BrillPostagger, "from_pretrained", fail)
    tagger = TugaTagger("auto", model=str(model_dir))
    assert tagger._brill is None
    assert tagger.tag(SENTENCES[0]) == TugaTagger("onnx", model=str(model_dir)).tag(SENTENCES[0])


def test_threads_env_reaches_session_options(model_dir, monkeypatch):
    import onnxruntime as ort
    seen = []
    real = ort.InferenceSession

    def spy(path, options, **kwargs):
        seen.append((options.intra_op_num_threads, options.inter_op_num_threads))
        return real(path, options, **kwargs)

    monkeypatch.setattr(ort, "InferenceSession", spy)
    monkeypatch.setenv("TUGATAGGER_ONNX_THREADS", "3")
    OnnxTagger.load(str(model_dir))
    monkeypatch.delenv("TUGATAGGER_ONNX_THREADS")
    OnnxTagger.load(str(model_dir))
    assert seen == [(3, 3), (0, 0)]
