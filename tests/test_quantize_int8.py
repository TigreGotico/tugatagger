"""train/quantize_int8.py: dynamic int8 quantization of a model directory and the agreement check."""
import json

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from test_onnx import DIM, LABELS, SENTENCES, build_model  # noqa: E402
from train import quantize_int8  # noqa: E402
from tugatagger import TugaTagger  # noqa: E402
from tugatagger.onnx_engine import OnnxTagger  # noqa: E402

WORDS = [[w for w, _ in TugaTagger("rules").tag(s)] for s in SENTENCES]


@pytest.fixture(autouse=True)
def tiny_data(monkeypatch):
    monkeypatch.setattr(quantize_int8, "gold_sentences", lambda count: {"tiny": WORDS[:count]})


@pytest.fixture
def float_dir(tmp_path):
    weights = np.random.default_rng(7).normal(size=(DIM, len(LABELS))).astype(np.float32)
    return build_model(tmp_path / "float", weights)


def build_matmul_model(path, rng):
    """features -> Gather rows of a table -> sum over slots -> MatMul -> logits."""
    table = rng.normal(size=(DIM, 8)).astype(np.float32)
    head = rng.normal(size=(8, len(LABELS))).astype(np.float32)
    graph = helper.make_graph(
        [helper.make_node("Gather", ["E", "features"], ["rows"], axis=0),
         helper.make_node("ReduceSum", ["rows", "axes"], ["pooled"], keepdims=0),
         helper.make_node("MatMul", ["pooled", "H"], ["logits"])],
        "window_matmul",
        [helper.make_tensor_value_info("features", TensorProto.INT64, [None, None])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [None, len(LABELS)])],
        [numpy_helper.from_array(table, "E"), numpy_helper.from_array(head, "H"),
         numpy_helper.from_array(np.array([1], np.int64), "axes")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    build_model(path, table[:, : len(LABELS)])  # tagger.json and a placeholder model.onnx
    onnx.save(model, str(path / "model.onnx"))
    return path


def test_gather_model_quantizes_loads_and_tags(float_dir, tmp_path):
    out = tmp_path / "int8"
    result = quantize_int8.run(float_dir, out)
    config = json.loads((out / "tagger.json").read_text())
    assert (config["quantize"], config["quantize_ops"], config["quantized_from"]) == ("int8", ["Gather"], "float")
    assert result["kept"] == "gather"
    assert config["reduce_range"] is True
    graph = onnx.load(str(out / "model.onnx")).graph
    # onnxruntime quantizes a Gather table per tensor, as uint8.
    assert {i.name: i.data_type for i in graph.initializer}["W_quantized"] == TensorProto.UINT8
    assert (out / "model.onnx").stat().st_size < 0.5 * (float_dir / "model.onnx").stat().st_size
    for sentence in SENTENCES:
        assert OnnxTagger.load(str(out)).tag(sentence) == OnnxTagger.load(str(float_dir)).tag(sentence)
    assert result["variants"]["gather"]["agreement"] == 100.0


def test_gather_off_keeps_the_table_float(tmp_path):
    source = build_matmul_model(tmp_path / "float", np.random.default_rng(3))
    out = tmp_path / "int8"
    quantize_int8.run(source, out, gather="no")
    config = json.loads((out / "tagger.json").read_text())
    assert config["quantize_ops"] == ["MatMul"]
    initializers = {i.name: i for i in onnx.load(str(out / "model.onnx")).graph.initializer}
    assert initializers["E"].data_type == TensorProto.FLOAT
    assert initializers["H_quantized"].data_type == TensorProto.INT8
    # reduce_range keeps int8 weights in -64..64; without it they reach -127..127 and saturate on CPUs without VNNI
    assert abs(numpy_helper.to_array(initializers["H_quantized"]).astype(int)).max() <= 64
    assert OnnxTagger.load(str(out)).tag(SENTENCES[0])


def test_choose_prefers_agreement_unless_gather_is_much_smaller():
    pick = quantize_int8.choose
    assert pick({"gather": {"agreement": 98.0, "size": 10}, "no-gather": {"agreement": 99.9, "size": 100}}) == "no-gather"
    assert pick({"gather": {"agreement": 99.6, "size": 10}, "no-gather": {"agreement": 99.9, "size": 100}}) == "gather"
    assert pick({"gather": {"agreement": 99.9, "size": 95}, "no-gather": {"agreement": 99.8, "size": 100}}) == "gather"
    assert pick({"gather": {"agreement": 99.6, "size": 95}, "no-gather": {"agreement": 99.9, "size": 100}}) == "no-gather"
