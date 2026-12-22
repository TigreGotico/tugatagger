"""The Python half of a model that the page runs with Pyodide: model inputs from the tugatagger feature
code, labels from the logits. The page tokenizes and runs the ONNX model in JavaScript.
"""
import json
import sys
import types

import numpy as np

# `tugatagger.onnx_engine` imports onnxruntime for the session and its errors. Pyodide has no
# onnxruntime and the page runs the model, so a stub lets the module load for `viterbi`.
if "onnxruntime" not in sys.modules:
    state = types.ModuleType("onnxruntime.capi.onnxruntime_pybind11_state")
    for name in ("Fail", "InvalidGraph", "InvalidProtobuf", "NoSuchFile"):
        setattr(state, name, type(name, (Exception,), {}))
    capi = types.ModuleType("onnxruntime.capi")
    capi.onnxruntime_pybind11_state = state
    stub = types.ModuleType("onnxruntime")
    stub.capi = capi
    sys.modules.update({"onnxruntime": stub, "onnxruntime.capi": capi, state.__name__: state})

from tugatagger.features import get_spec
from tugatagger.onnx_engine import viterbi


class PyModel:
    """The feature spec and the decoder of one `tagger.json`."""

    def __init__(self, tagger_json: str):
        config = json.loads(tagger_json)
        self.labels = config["labels"]
        self.extract = get_spec(config["features"]["name"])
        self.params = config["features"]["params"]
        self.local = config.get("decode") == "viterbi-local"
        self.path_scores = None
        if config.get("decode") in ("viterbi", "viterbi-local"):
            self.path_scores = tuple(np.asarray(config[k], np.float32) for k in ("transitions", "start", "end"))

    def inputs(self, words, input_names):
        """[(input name, shape, int64 bytes)] of the ONNX inputs `input_names` for the syntactic `words`."""
        ids = self.extract(list(words), **self.params)
        feed = {n: ids[n][None] for n in input_names} if isinstance(ids, dict) else {"features": ids}
        return [(name, list(array.shape), array.tobytes()) for name, array in feed.items()]

    def labels_of(self, logits):
        """One UPOS label per word from the float32 `logits` of the model run: a buffer, or a JavaScript typed array."""
        buffer = logits.to_py() if hasattr(logits, "to_py") else logits
        logits = np.frombuffer(buffer, np.float32).reshape(-1, len(self.labels))
        if self.path_scores:
            return [self.labels[i] for i in viterbi(logits, *self.path_scores, local=self.local)]
        return [self.labels[i] for i in logits.argmax(axis=1)]
