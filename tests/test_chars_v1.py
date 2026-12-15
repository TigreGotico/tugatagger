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


def tiny_batch():
    feats = get_spec("chars-v1")(["O", "gato", "preto", "."], DIM, CHARS)
    return {n: torch.from_numpy(a)[None] for n, a in feats.items()}


def test_word_dropout_hides_about_p_of_the_ids_in_train_mode_only():
    from train.bilstm_chars import DROPPED, drop_ids
    ids = torch.arange(1, 20001).reshape(1, 20000)
    torch.manual_seed(0)
    dropped = (drop_ids(ids, 0.25) == DROPPED).float().mean().item()
    assert 0.24 < dropped < 0.26
    morph = torch.arange(1, 6001).reshape(1, 200, 30)
    out = drop_ids(morph, 0.5)
    assert ((out == DROPPED).all(-1) | (out == morph).all(-1)).all()  # a token drops all its morph ids or none

    model = CharBiLSTMTagger(len(CHARS) + 2, len(LABELS), dim=DIM, char_emb=8, char_hidden=8, word_emb=8, hidden=8, dropout=0.0)
    model.word_dropout = 1.0
    seen = []
    model.word_emb.register_forward_hook(lambda m, args, out: seen.append(args[0]))
    batch = tiny_batch()
    model.train()(**batch)
    assert seen[-1].eq(DROPPED).all()
    model.eval()(**batch)
    assert seen[-1].equal(batch["words"])


def test_crf_viterbi_on_the_onnx_model_equals_torch_viterbi(tmp_path):
    from train.bilstm_chars import onnx_paths, path_scores
    import onnxruntime as ort
    torch.manual_seed(0)
    model = CharBiLSTMTagger(len(CHARS) + 2, len(LABELS), dim=DIM, char_emb=8, char_hidden=8, word_emb=8, hidden=8,
                             crf=True).eval()
    with torch.no_grad():  # strong transitions, so that the path differs from the argmax
        model.trans.copy_(torch.randn(len(LABELS), len(LABELS)) * 5)
        model.start.copy_(torch.randn(len(LABELS)))
        model.end.copy_(torch.randn(len(LABELS)))
    export(model, "chars-v1", {"dim": DIM, "chars": CHARS}, tmp_path)
    session = ort.InferenceSession(str(tmp_path / "model.onnx"), providers=["CPUExecutionProvider"])
    assert [i.name for i in session.get_inputs()] == ["chars", "words"]
    assert set(path_scores(model)) == {"transitions", "start", "end"}
    items = [(get_spec("chars-v1")(tokens, DIM, CHARS), np.zeros(len(tokens), np.int64), 1.0)  # sorted by length, as main does
             for tokens in (["Ela", "corre"], ["Lisboa", "é", "bonita"], ["O", "gato", "preto", "."])]
    onnx_pred, torch_pred = onnx_paths(session, model, items)
    assert onnx_pred.tolist() == torch_pred.tolist() and len(onnx_pred) == 9
    paths = [model.decode(torch.ones(1, len(y), dtype=torch.bool), **{n: torch.from_numpy(a)[None] for n, a in f.items()})[0]
             for f, y, _ in items]
    assert torch.cat(paths).tolist() == onnx_pred.tolist()
    logits = np.concatenate([session.run(["logits"], {n: a[None] for n, a in f.items()})[0][0].argmax(-1) for f, _, _ in items])
    assert logits.tolist() != onnx_pred.tolist()
