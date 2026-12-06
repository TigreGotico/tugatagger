"""The CRF tagger: Viterbi decoding, the torch model, and the export to ONNX plus Viterbi."""
import itertools
import json

import numpy as np
import pytest

pytest.importorskip("onnxruntime")
torch = pytest.importorskip("torch")

from tugatagger.onnx_engine import OnnxTagger, viterbi  # noqa: E402
from train.crf import CRFTagger, IGNORE, batches, encode, export, path_scores, train_epoch  # noqa: E402

DIM = 4096
EXAMPLES = [
    (["O", "gato", "come", "."], ["DET", "NOUN", "VERB", "PUNCT"]),
    (["A", "casa", "é", "bonita", "."], ["DET", "NOUN", "AUX", "ADJ", "PUNCT"]),
    (["Ela", "corre", "muito", "."], ["PRON", "VERB", "ADV", "PUNCT"]),
]
LABELS = sorted({t for _, tags in EXAMPLES for t in tags})


def path_score(path, logits, trans, start, end):
    return (start[path[0]] + end[path[-1]] + sum(logits[t, y] for t, y in enumerate(path))
            + sum(trans[a, b] for a, b in zip(path, path[1:])))


def test_viterbi_equals_brute_force_on_three_labels():
    logits = np.array([[2.0, 1.0, 0.0], [0.5, 0.6, 0.0], [0.0, 1.0, 1.1], [3.0, 0.0, 0.0]])
    trans = np.array([[-2.0, -5.0, 1.0], [0.0, -3.0, -4.0], [1.0, 0.5, -2.0]])
    start = np.array([0.0, -1.0, 0.5])
    end = np.array([0.2, 0.0, -2.0])
    best = max(itertools.product(range(3), repeat=4), key=lambda p: path_score(p, logits, trans, start, end))
    assert viterbi(logits, trans, start, end) == list(best)
    assert list(best) != logits.argmax(axis=1).tolist()


def test_viterbi_one_token():
    assert viterbi(np.array([[0.0, 1.0, 0.0]]), np.zeros((3, 3)), np.array([0.0, 0.0, 5.0]), np.zeros(3)) == [2]


def tiny_model():
    torch.manual_seed(0)
    model = CRFTagger(DIM, len(LABELS))
    items = encode(EXAMPLES, LABELS, "window-v1", DIM)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    import random
    train_epoch(model, optimizer, items, 2, random.Random(0), torch.device("cpu"))
    return model, items


def test_nll_is_the_log_of_the_path_probability():
    """With zero emissions the NLL of a 2-token gold path is log(L * L) minus the path score of zero."""
    model = CRFTagger(DIM, 3)
    ids, mask, gold, _ = next(batches(encode([(["a", "b"], ["X", "Y"])], ["X", "Y", "Z"], "window-v1", DIM), 1, False, None))
    assert model.nll(ids, mask, gold).item() == pytest.approx(np.log(9))
    gold[0, 1] = IGNORE  # a token with no tag is summed out
    assert model.nll(ids, mask, gold).item() == pytest.approx(np.log(3))


def test_onnx_and_viterbi_equal_torch_viterbi(tmp_path):
    model, items = tiny_model()
    with torch.no_grad():  # strong transitions, so that the path differs from the argmax
        model.trans.copy_(torch.randn(len(LABELS), len(LABELS)) * 5)
        model.start.copy_(torch.randn(len(LABELS)))
        model.end.copy_(torch.randn(len(LABELS)))
    export(model, LABELS, DIM, tmp_path)
    (tmp_path / "tagger.json").write_text(json.dumps({
        "labels": LABELS, "decode": "viterbi", **path_scores(model),
        "features": {"name": "window-v1", "params": {"dim": DIM}}}))
    tagger = OnnxTagger.load(str(tmp_path))
    argmax_differs = 0
    for words, _ in EXAMPLES:
        ids = torch.from_numpy(items[[w for w, _ in EXAMPLES].index(words)][0])[None]
        expected = [LABELS[i] for i in model.decode(ids, torch.ones(ids.shape[:2], dtype=torch.bool))[0].tolist()]
        got = [t for _, t in tagger.tag(" ".join(words))]
        assert got == expected
        argmax = [LABELS[i] for i in model.emissions(ids, torch.ones(ids.shape[:2], dtype=torch.bool))[0].argmax(-1).tolist()]
        argmax_differs += got != argmax
    assert argmax_differs > 0


def test_a_model_without_decode_stays_argmax(tmp_path):
    model, _ = tiny_model()
    with torch.no_grad():
        model.trans.copy_(torch.randn(len(LABELS), len(LABELS)) * 5)
    export(model, LABELS, DIM, tmp_path)
    (tmp_path / "tagger.json").write_text(json.dumps({
        "labels": LABELS, "features": {"name": "window-v1", "params": {"dim": DIM}}}))
    tagger = OnnxTagger.load(str(tmp_path))
    assert tagger.path_scores is None
    words = EXAMPLES[1][0]
    ids = torch.from_numpy(encode([(words, EXAMPLES[1][1])], LABELS, "window-v1", DIM)[0][0])[None]
    expected = model.emissions(ids, torch.ones(ids.shape[:2], dtype=torch.bool))[0].argmax(-1).tolist()
    assert [t for _, t in tagger.tag(" ".join(words))] == [LABELS[i] for i in expected]
