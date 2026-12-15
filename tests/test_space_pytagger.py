"""space/pytagger.py, the Python half of the Pyodide models of the page, tags as the `onnx` engine does."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("huggingface_hub")
pytest.importorskip("tugamorph")

from tugatagger.onnx_engine import OnnxTagger
from tugatagger.span import tag_surface, tokenize

SPACE = Path(__file__).parents[1] / "space"
FIXTURE = json.loads((SPACE / "fixture.json").read_text(encoding="utf-8"))
REPO = "TigreGotico/tugatagger-models"
# A linear model, the BiLSTM (named inputs) and a Viterbi model with local normalisation.
MODELS = ["linearsvc-morph-v1-clean-2e16-int16", "bilstm-morph-v1-clean-int8", "nupyml-memm-morph-v1-clean-int8"]

spec = importlib.util.spec_from_file_location("pytagger", SPACE / "pytagger.py")
pytagger = importlib.util.module_from_spec(spec)
sys.modules["pytagger"] = pytagger
spec.loader.exec_module(pytagger)


@pytest.mark.parametrize("folder", MODELS)
def test_inputs_and_labels_give_the_tags_of_the_onnx_engine(folder):
    tagger = OnnxTagger.load(f"{REPO}/{folder}", FIXTURE["revision"])
    model = pytagger.PyModel(json.dumps(tagger.config))
    names = [i.name for i in tagger.session.get_inputs()]

    def tag_words(words):
        feed = {name: np.frombuffer(raw, np.int64).reshape(shape) for name, shape, raw in model.inputs(words, names)}
        logits = tagger.session.run(["logits"], feed)[0]
        return model.labels_of(logits.tobytes())

    for entry in FIXTURE["sentences"][:20]:
        tokens = [m.group() for m in tokenize(entry["text"])]
        assert tag_surface(tokens, tag_words) == tagger.tag(entry["text"]), entry["text"]

