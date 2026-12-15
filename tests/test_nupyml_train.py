"""The nupyml training script: each model trains, exports, and the ONNX engine tags as nupyml does."""
import json

import numpy as np
import pytest

pytest.importorskip("nupyml")
pytest.importorskip("onnxruntime")

from train import nupyml_taggers  # noqa: E402
from train.data import guard  # noqa: E402
from tugatagger.features import get_spec  # noqa: E402
from tugatagger.onnx_engine import OnnxTagger  # noqa: E402

DIM = 4096
EXAMPLES = [
    (["O", "gato", "come", "."], ["DET", "NOUN", "VERB", "PUNCT"]),
    (["A", "casa", "é", "bonita", "."], ["DET", "NOUN", "AUX", "ADJ", "PUNCT"]),
    (["Ela", "corre", "muito", "."], ["PRON", "VERB", "ADV", "PUNCT"]),
    (["O", "cão", "_", "dorme", "."], ["DET", "NOUN", None, "VERB", "PUNCT"]),
]
SENTENCE = ["O", "gato", "come", "."]
MODELS = ["hashed-linear", "crf", "perceptron", "memm", "hmm"]


def train(tmp_path, monkeypatch, model, *extra):
    pooled = {"bosque": {"train": EXAMPLES, "dev": [(["A", "gata", "come", "."], ["DET", "NOUN", "VERB", "PUNCT"])],
                         "test": []},
              "gsd": {"train": [], "dev": [], "test": [(SENTENCE, ["DET", "NOUN", "VERB", "SYM"])]}}
    monkeypatch.setattr(nupyml_taggers, "build", lambda sources, seed, cap: guard(pooled, ["bosque"]))
    return nupyml_taggers.main(["--model", model, "--out", str(tmp_path), "--dim", str(DIM), *extra])


def own_tags(model, tmp_path, spec="window-v1"):
    """Tags of SENTENCE by nupyml's own predict, on the id rows that the model reads."""
    labels = json.loads((tmp_path / "tagger.json").read_text())["labels"]
    columns = nupyml_taggers.HMM_SLOTS[spec] if isinstance(model, nupyml_taggers.HMMTagger) else None
    ids = nupyml_taggers.view(get_spec(spec)(SENTENCE, DIM), columns)
    return [labels[i] for i in model.predict([ids])[0]]


@pytest.mark.parametrize("name", MODELS)
def test_model_trains_exports_and_the_engine_tags_as_nupyml(name, tmp_path, monkeypatch):
    model = train(tmp_path, monkeypatch, name)
    config = json.loads((tmp_path / "tagger.json").read_text())
    assert config["features"] == {"name": "window-v1", "params": {"dim": DIM}}
    assert config.get("decode") == {"hashed-linear": None, "memm": "viterbi-local"}.get(name, "viterbi")
    assert config["metrics"]["onnx_nupyml_agreement"] == {"gsd": 100.0}
    assert [tag for _, tag in OnnxTagger.load(str(tmp_path)).tag("O gato come .")] == own_tags(model, tmp_path)


def test_grid_selects_on_dev(tmp_path, monkeypatch):
    train(tmp_path, monkeypatch, "hmm", "--grid")
    config = json.loads((tmp_path / "tagger.json").read_text())
    assert len(config["trained_on"]["grid"]) == 3


def test_int16_model_loads_with_a_scale(tmp_path, monkeypatch):
    model = train(tmp_path, monkeypatch, "crf", "--quantize", "int16")
    config = json.loads((tmp_path / "tagger.json").read_text())
    assert config["quantize"] == "int16" and config["scale"] == pytest.approx(np.abs(model.weights_).max() / 32767, rel=1e-6)
    assert len(OnnxTagger.load(str(tmp_path)).tag("O gato come .")) == 4


def test_hmm_morph_v1_reads_the_word_slot(tmp_path, monkeypatch):
    pytest.importorskip("tugamorph")
    model = train(tmp_path, monkeypatch, "hmm", "--features", "morph-v1")
    assert [tag for _, tag in OnnxTagger.load(str(tmp_path)).tag("O gato come .")] == own_tags(model, tmp_path, "morph-v1")


def test_hmm_refuses_int16(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        train(tmp_path, monkeypatch, "hmm", "--quantize", "int16")


@pytest.mark.parametrize("local", [False, True])
def test_engine_viterbi_equals_nupyml_chain(local):
    from nupyml.sequence import _chain
    from tugatagger.onnx_engine import viterbi
    rng = np.random.default_rng(3)
    for length in (1, 2, 7, 30):
        logits, trans = rng.normal(size=(length, 6)), rng.normal(size=(6, 6))
        start, end = rng.normal(size=6), rng.normal(size=6)
        expected = _chain.viterbi(logits, np.array([length]), trans, start, end, local)[0].tolist()
        assert viterbi(logits, trans, start, end, local=local) == expected
