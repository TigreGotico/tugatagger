"""The `wordpiece-v1` spec, the BERT export of `train/bert.py` and the engine path for it."""
import json

import numpy as np
import pytest

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
tokenizers = pytest.importorskip("tokenizers")
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from tokenizers import Tokenizer, models, normalizers, pre_tokenizers  # noqa: E402
from transformers import BertConfig, BertForTokenClassification, PreTrainedTokenizerFast  # noqa: E402

from tugatagger.features import wordpiece_v1  # noqa: E402
from tugatagger.onnx_engine import OnnxTagger  # noqa: E402
import train.bert as bert  # noqa: E402
from train.bert import IGNORE, encode, export, onnx_paths, predict  # noqa: E402

LABELS = ["NOUN", "VERB", "DET", "PUNCT", "ADJ"]
VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "o", "gato", "preto", "come", "peixe", ".", "##s", "pre", "##to"]


def tiny_tokenizer():
    tok = Tokenizer(models.WordPiece({t: i for i, t in enumerate(VOCAB)}, unk_token="[UNK]"))
    tok.normalizer = normalizers.BertNormalizer(lowercase=False)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    return tok


def tiny_model():
    torch.manual_seed(0)
    config = BertConfig(vocab_size=len(VOCAB), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                        intermediate_size=32, max_position_embeddings=64, num_labels=len(LABELS))
    return BertForTokenClassification(config).eval()


def save(tmp_path, model, tok):
    export(model, tmp_path)
    PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", cls_token="[CLS]", sep_token="[SEP]",
                            pad_token="[PAD]", mask_token="[MASK]").save_pretrained(tmp_path)
    (tmp_path / "tagger.json").write_text(json.dumps({
        "labels": LABELS, "features": {"name": "wordpiece-v1", "params": {"tokenizer": "tokenizer.json", "max_positions": 64}},
        "trained_on": {}, "metrics": {}, "data_terms": {}}))


def test_first_piece_alignment():
    tok = tiny_tokenizer()
    (chunk,) = wordpiece_v1(["o", "gatos", "pretos", "xyz", "."], tok, 64)
    # [CLS] o gato ##s preto ##s [UNK] . [SEP]; "xyz" has no vocabulary piece and becomes [UNK] as one piece
    pieces = [VOCAB[i] for i in chunk["input_ids"]]
    assert pieces == ["[CLS]", "o", "gato", "##s", "preto", "##s", "[UNK]", ".", "[SEP]"]
    assert chunk["first"].tolist() == [1, 2, 4, 6, 7]
    assert chunk["attention_mask"].tolist() == [1] * 9


def test_long_sentence_is_chunked_by_whole_words():
    tok = tiny_tokenizer()
    words = ["gatos"] * 5 + ["."]  # 2 pieces each, then 1
    chunks = wordpiece_v1(words, tok, 6)  # 4 pieces of room
    assert [len(c["first"]) for c in chunks] == [2, 2, 2]
    assert sum(len(c["first"]) for c in chunks) == len(words)
    assert all(len(c["input_ids"]) <= 6 for c in chunks)


def test_training_labels_only_first_piece():
    tok = tiny_tokenizer()
    (_, y, w), = encode([(["o", "gatos", "."], ["DET", "NOUN", None])], LABELS, tok, 64, 0.5)
    # [CLS] o gato ##s . [SEP]
    assert y.tolist() == [IGNORE, LABELS.index("DET"), LABELS.index("NOUN"), IGNORE, IGNORE, IGNORE] and w == 0.5


def test_onnx_logits_equal_torch_and_engine_tags(tmp_path):
    tok, model = tiny_tokenizer(), tiny_model()
    model.train()
    save(tmp_path, model, tok)
    assert not model.training, "export must leave the model in eval mode, else dropout changes the expected logits"
    tagger = OnnxTagger.load(str(tmp_path))
    words = ["o", "gatos", "preto", "come", "peixe", "."]
    (chunk,) = wordpiece_v1(words, tok, 64)
    with torch.no_grad():
        expected = model(input_ids=torch.from_numpy(chunk["input_ids"])[None],
                         attention_mask=torch.from_numpy(chunk["attention_mask"])[None]).logits[0][chunk["first"]]
    assert tagger._tag_words(words) == [LABELS[i] for i in expected.argmax(-1)]
    assert [tag for _, tag in tagger.tag("O gato preto.")] == tagger._tag_words(["O", "gato", "preto", "."])


def test_chunked_sentence_is_tagged_in_full(tmp_path):
    tok, model = tiny_tokenizer(), tiny_model()
    save(tmp_path, model, tok)
    cfg = json.loads((tmp_path / "tagger.json").read_text())
    cfg["features"]["params"]["max_positions"] = 8
    (tmp_path / "tagger.json").write_text(json.dumps(cfg))
    words = ["gatos", "preto", "come"] * 4
    assert len(OnnxTagger.load(str(tmp_path))._tag_words(words)) == len(words)


def test_parity_onnx_vs_torch(tmp_path):
    import onnxruntime as ort
    tok, model = tiny_tokenizer(), tiny_model()
    save(tmp_path, model, tok)
    exs = [(["o", "gatos", "preto", "."], ["DET", "NOUN", "ADJ", "PUNCT"]), (["come", "peixe"], ["VERB", "NOUN"])]
    items = sorted(encode(exs, LABELS, tok, 64), key=lambda i: len(i[1]))
    session = ort.InferenceSession(str(tmp_path / "model.onnx"), providers=["CPUExecutionProvider"])
    onnx_pred, torch_pred = onnx_paths(session, model, items, 0)
    assert len(onnx_pred) == 6 and np.array_equal(onnx_pred, torch_pred)


def test_missing_tokenizers_names_the_extra(tmp_path, monkeypatch):
    import sys
    from tugatagger.features import load_tokenizer
    monkeypatch.setitem(sys.modules, "tokenizers", None)
    with pytest.raises(ImportError, match=r"tugatagger\[bert\]"):
        load_tokenizer(str(tmp_path / "tokenizer.json"))


def fake_run(monkeypatch, tmp_path, export_fn, extra=(), exs=None):
    """Run `train.bert.main` on tiny data and a tiny random model, with `export_fn` as the export step."""
    from train.data import Data
    tok = PreTrainedTokenizerFast(tokenizer_object=tiny_tokenizer(), unk_token="[UNK]", cls_token="[CLS]",
                                  sep_token="[SEP]", pad_token="[PAD]", mask_token="[MASK]")
    exs = exs or [(["o", "gatos", "preto", "."], ["DET", "NOUN", "ADJ", "PUNCT"]), (["come", "peixe"], ["VERB", "NOUN"])]
    name = next(iter(bert.DATASETS))
    data = Data(sources=[name], train={name: exs}, dev={name: exs}, test={name: exs})
    monkeypatch.setattr(bert, "build", lambda *a: data)
    monkeypatch.setattr(bert, "chosen", lambda args: [name])
    monkeypatch.setattr(bert.AutoTokenizer, "from_pretrained", lambda *a, **k: tok)
    monkeypatch.setattr(bert.AutoModelForTokenClassification, "from_pretrained",
                        lambda *a, **k: BertForTokenClassification(tiny_model().config))
    monkeypatch.setattr(bert, "export", export_fn)
    monkeypatch.setattr("sys.argv", ["bert", "--out", str(tmp_path), "--device", "cpu", "--epochs", "1", *extra])
    bert.main()


def test_state_is_saved_before_export(tmp_path, monkeypatch):
    def boom(model, path):
        raise RuntimeError("export failed")

    with pytest.raises(RuntimeError, match="export failed"):
        fake_run(monkeypatch, tmp_path, boom)
    state = torch.load(tmp_path / "torch_state.pt")
    meta = json.loads((tmp_path / "run.json").read_text())
    assert state["labels"] == ["ADJ", "DET", "NOUN", "PUNCT", "VERB"] == meta["labels"]
    assert meta["features"]["name"] == "wordpiece-v1" and meta["metrics"]["upos_dev_macro"] is not None
    assert meta["trained_on"]["treebanks"] and meta["data_terms"]["base_model"]


def test_export_only_reproduces_the_model(tmp_path, monkeypatch):
    import onnxruntime as ort
    with pytest.raises(RuntimeError):
        fake_run(monkeypatch, tmp_path, lambda m, p: (_ for _ in ()).throw(RuntimeError()))
    monkeypatch.setattr(bert, "export", export)
    out = tmp_path / "again"
    monkeypatch.setattr("sys.argv", ["bert", "--export-only", str(tmp_path / "torch_state.pt"), "--out", str(out)])
    bert.main()
    state = torch.load(tmp_path / "torch_state.pt")
    model = bert.fresh_cpu_model(bert.AutoConfig.for_model(**state["config"]), state["state_dict"])
    ids = torch.tensor([[2, 6, 7, 3]])
    with torch.no_grad():
        expected = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits.numpy()
    session = ort.InferenceSession(str(out / "model.onnx"), providers=["CPUExecutionProvider"])
    got = session.run(["logits"], {"input_ids": ids.numpy(), "attention_mask": np.ones((1, 4), np.int64)})[0]
    assert np.allclose(got, expected, atol=1e-5)
    assert json.loads((out / "tagger.json").read_text())["labels"] == state["labels"]
    assert (out / "tokenizer.json").exists()


def test_export_ignores_the_given_models_kernels(tmp_path):
    """The traced model is a fresh one, so a kernelized or CUDA-bound layer of the trained model never enters the graph."""
    model = tiny_model()
    class Unusable(torch.nn.Module):
        def forward(self, x):
            raise AssertionError("the trained model's activation was traced")

    model.bert.encoder.layer[0].intermediate.intermediate_act_fn = Unusable()
    export(model, tmp_path)
    assert (tmp_path / "model.onnx").exists()


def test_op_domain_check_rejects_custom_ops(tmp_path):
    import onnx
    from onnx import TensorProto, helper
    node = helper.make_node("Gelu", ["x"], ["y"], domain="kernels.custom")
    graph = helper.make_graph([node], "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])])
    onnx.save(helper.make_model(graph), str(tmp_path / "m.onnx"))
    with pytest.raises(AssertionError, match="kernels.custom"):
        bert.assert_standard_ops(tmp_path / "m.onnx")
    export(tiny_model(), tmp_path)


def second_stage(monkeypatch, tmp_path, exs=None):
    """Run a second stage from the first stage's state in `tmp_path`."""
    out = tmp_path / "stage2"
    state = tmp_path / "torch_state.pt"
    fake_run(monkeypatch, out, export, ["--init", str(state), "--lr", "0"], exs)
    return out


def test_init_starts_from_the_saved_weights(tmp_path, monkeypatch):
    fake_run(monkeypatch, tmp_path, export)
    first = torch.load(tmp_path / "torch_state.pt")
    ids = torch.tensor([[2, 6, 7, 3]])
    model, labels, _ = bert.load_init(tmp_path / "torch_state.pt", torch.device("cpu"))
    reference = bert.fresh_cpu_model(bert.AutoConfig.for_model(**first["config"]), first["state_dict"])
    with torch.no_grad():
        assert torch.equal(model.eval()(input_ids=ids).logits, reference(input_ids=ids).logits)
    assert labels == first["labels"]
    # the stub base is random: equal weights after lr 0 prove the run started from the saved ones
    out = second_stage(monkeypatch, tmp_path)
    second = torch.load(out / "torch_state.pt")
    assert second["labels"] == first["labels"]
    for k, v in first["state_dict"].items():
        assert torch.equal(second["state_dict"][k], v), k


def test_init_keeps_all_saved_labels_when_data_has_fewer(tmp_path, monkeypatch):
    fake_run(monkeypatch, tmp_path, export)
    out = second_stage(monkeypatch, tmp_path, [(["come", "peixe"], ["VERB", "NOUN"])])
    meta = json.loads((out / "run.json").read_text())
    assert meta["labels"] == ["ADJ", "DET", "NOUN", "PUNCT", "VERB"]
    assert torch.load(out / "torch_state.pt")["state_dict"]["classifier.weight"].shape[0] == 5


def test_init_refuses_an_unseen_label(tmp_path, monkeypatch):
    fake_run(monkeypatch, tmp_path, export)
    with pytest.raises(SystemExit, match="ADV"):
        second_stage(monkeypatch, tmp_path, [(["o", "gato"], ["DET", "ADV"])])


def test_init_is_recorded_in_tagger_json(tmp_path, monkeypatch):
    import hashlib
    fake_run(monkeypatch, tmp_path, export)
    out = second_stage(monkeypatch, tmp_path)
    init = json.loads((out / "run.json").read_text())["trained_on"]["init"]
    first = json.loads((tmp_path / "run.json").read_text())["trained_on"]
    assert init["sha256"] == hashlib.sha256((tmp_path / "torch_state.pt").read_bytes()).hexdigest()
    assert init["treebanks"] == first["treebanks"] and init["variant"] == first["variant"]
    assert init["balance"] == first["balance"] and init["architecture"]["base"] == first["architecture"]["base"]
    assert "init" not in first


def test_init_refuses_another_base(tmp_path, monkeypatch):
    fake_run(monkeypatch, tmp_path, export)
    run = json.loads((tmp_path / "run.json").read_text())
    run["trained_on"]["architecture"]["base"] = "other/base-model"
    (tmp_path / "run.json").write_text(json.dumps(run))
    with pytest.raises(SystemExit, match="other/base-model"):
        second_stage(monkeypatch, tmp_path)


def test_init_without_run_json_names_the_file(tmp_path, monkeypatch):
    fake_run(monkeypatch, tmp_path, export)
    (tmp_path / "run.json").unlink()
    with pytest.raises(SystemExit, match="run.json"):
        second_stage(monkeypatch, tmp_path)
