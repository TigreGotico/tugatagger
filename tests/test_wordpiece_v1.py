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
