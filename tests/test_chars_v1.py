"""The `chars-v1` feature spec and the engine path for sequence models."""
import hashlib
import json
import zlib

import numpy as np
import pytest

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from tugatagger.features import CHARS_V1_WIDTH, chars_v1, get_spec  # noqa: E402
from tugatagger.onnx_engine import OnnxTagger  # noqa: E402

CHARS = "abcdeglmnoprstuv"
DIM = 1000


def test_chars_v1_values():
    out = chars_v1(["O", "gato", "Árvore"], DIM, CHARS)
    assert out["chars"].shape == (3, CHARS_V1_WIDTH) and out["chars"].dtype == np.int64
    # "a" is index 0 of CHARS, so id 2; "O" is not in CHARS (case kept), so id 1; pad is 0
    assert out["chars"][0].tolist() == [1] + [0] * 23
    assert out["chars"][1].tolist() == [2 + CHARS.index(c) for c in "gato"] + [0] * 20
    assert out["chars"][2].tolist() == [1, 2 + CHARS.index("r"), 2 + CHARS.index("v"), 2 + CHARS.index("o"),
                                        2 + CHARS.index("r"), 2 + CHARS.index("e")] + [0] * 18
    assert out["words"].dtype == np.int64
    # independent: CRC-32 of the lower-case UTF-8 word
    assert out["words"].tolist() == [zlib.crc32(w) % DIM for w in (b"o", b"gato", "árvore".encode())]


def test_chars_v1_cuts_long_words():
    out = chars_v1(["a" * 40], DIM, CHARS)
    assert out["chars"][0].tolist() == [2] * CHARS_V1_WIDTH


torch = pytest.importorskip("torch")
from train.bilstm_chars import CharBiLSTMTagger, export  # noqa: E402

LABELS = ["NOUN", "VERB", "DET", "PUNCT", "ADJ"]


@pytest.mark.parametrize("arch", [
    {"cell": "lstm"}, {"cell": "gru"}, {"cell": "gru", "bidirectional": False},
    {"cell": "lstm", "char_encoder": "cnn"}, {"cell": "gru", "morph": True}])
def test_onnx_logits_equal_torch(tmp_path, arch):
    spec = "chars-morph-v1" if arch.get("morph") else "chars-v1"
    if spec == "chars-morph-v1":
        pytest.importorskip("tugamorph")
    torch.manual_seed(0)
    model = CharBiLSTMTagger(len(CHARS) + 2, len(LABELS), dim=DIM, char_emb=8, char_hidden=8, word_emb=8,
                             hidden=8, **arch).eval()
    export(model, spec, {"dim": DIM, "chars": CHARS}, tmp_path)
    (tmp_path / "tagger.json").write_text(json.dumps({
        "labels": LABELS, "features": {"name": spec, "params": {"dim": DIM, "chars": CHARS}},
        "trained_on": {}, "metrics": {}, "data_terms": {}}))
    tagger = OnnxTagger.load(str(tmp_path))
    for tokens in (["O", "gato", "preto", "."], ["Lisboa", "é", "bonita"]):
        feats = get_spec(spec)(tokens, DIM, CHARS)
        with torch.no_grad():
            expected = model(**{n: torch.from_numpy(a)[None] for n, a in feats.items()})[0]
        feed = {n: a[None] for n, a in feats.items()}
        got = tagger.session.run(["logits"], feed)[0][0]
        assert np.abs(got - expected.numpy()).max() < 1e-4
        assert tagger._tag_words(tokens) == [LABELS[i] for i in expected.argmax(-1)]


def test_split_long_cuts_training_sentences():
    pytest.importorskip("torch")
    from train.bilstm_chars import split_long
    items = [({"words": np.arange(300)}, np.arange(300), 0.5), ({"words": np.arange(5)}, np.arange(5), 1.0)]
    pieces = split_long(items, 128)
    assert [len(y) for _, y, _ in pieces] == [128, 128, 44, 5]
    assert pieces[2][0]["words"][0] == 256 and pieces[2][2] == 0.5


def test_word_vectors_start_the_word_embedding(tmp_path, capsys):
    from train.bilstm_chars import init_word_embedding
    gato, upper, preto, cut = [1, 2, 3, 4, 5, 6, 7, 8], [3, 2, 1, 0, 1, 2, 3, 4], [0, 0, 0, 0, 1, 1, 1, 1], [9] * 8
    vec = tmp_path / "tiny.vec"
    vec.write_text("4 8\n" + "".join(f"{w} {' '.join(map(str, v))}\n" for w, v in
                                     (("gato", gato), ("Gato", upper), ("preto", preto), ("cortado", cut))))
    torch.manual_seed(0)
    model = CharBiLSTMTagger(len(CHARS) + 2, len(LABELS), dim=DIM, char_emb=8, char_hidden=8, word_emb=8, hidden=8)
    before = model.word_emb.weight.detach().clone()
    read, rows, sha = init_word_embedding(model.word_emb, vec, {"dim": DIM, "chars": CHARS}, limit=3)
    ids = {w: zlib.crc32(w.encode()) % DIM for w in ("gato", "preto", "cortado")}
    weight = model.word_emb.weight.detach().numpy()
    # "gato" and "Gato" share an id: the row is their mean
    assert np.allclose(weight[ids["gato"]], (np.array(gato) + np.array(upper)) / 2)
    assert np.allclose(weight[ids["preto"]], preto)
    # the fourth word is past the limit
    assert np.array_equal(weight[ids["cortado"]], before[ids["cortado"]].numpy())
    assert (read, rows) == (3, 2)
    assert sha == hashlib.sha256(vec.read_bytes()).hexdigest()
    assert "read 3 words from tiny.vec, set 2 of 1000 embedding rows" in capsys.readouterr().out
