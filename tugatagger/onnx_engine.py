"""The `onnx` engine: one ONNX model and its `tagger.json`, see docs/onnx.md."""
import json
import logging
import os
from importlib.metadata import version
from typing import List, Optional, Tuple

import numpy as np
import onnxruntime as ort
from onnxruntime.capi.onnxruntime_pybind11_state import Fail, InvalidGraph, InvalidProtobuf, NoSuchFile

# What InferenceSession raises for a corrupt, invalid or missing model file.
LOAD_ERRORS = (Fail, InvalidGraph, InvalidProtobuf, NoSuchFile)

from tugatagger.features import SPEC_PACKAGES, get_spec, load_tokenizer, require_tokenizers
from tugatagger.span import tag_surface, tokenize

MODEL_FILES = ("model.onnx", "tagger.json")
WORDPIECE = "wordpiece-v1"
DEFAULT_REPO = "TigreGotico/tugatagger-models"
LOG = logging.getLogger("tugatagger")


def resolve_model(model: str) -> Tuple[Optional[str], str]:
    """(repo id, folder) of a Hugging Face model, or (None, directory) of a local one.

    The first rule that fits wins: an existing local directory; a name with no "/", a folder of
    DEFAULT_REPO; "<owner>/<repo>/<folder>", a folder of that repo. A name of two parts is an error.
    """
    if os.path.isdir(model):
        return None, model
    parts = model.split("/")
    if len(parts) == 1:
        return DEFAULT_REPO, model
    if len(parts) >= 3:
        return "/".join(parts[:2]), "/".join(parts[2:])
    raise ValueError(f"Model {model!r} is not a local directory, a folder name or '<owner>/<repo>/<folder>'.")


def _log_normalise(scores: np.ndarray, axis: int) -> np.ndarray:
    peak = scores.max(axis=axis, keepdims=True)
    return scores - (peak + np.log(np.exp(scores - peak).sum(axis=axis, keepdims=True)))


def viterbi(logits: np.ndarray, transitions: np.ndarray, start: np.ndarray, end: np.ndarray,
            local: bool = False) -> List[int]:
    """The label path with the highest score: the sum of its logits, transitions, start and end scores.

    With `local`, each step is log-normalised over the next label, as in a locally normalised chain (MEMM).
    """
    delta = _log_normalise(start + logits[0], 0) if local else start + logits[0]
    back = []
    for row in logits[1:]:
        if local:
            step = delta[:, None] + _log_normalise(transitions + row, 1)
            delta = step.max(axis=0)
        else:
            step = delta[:, None] + transitions
            delta = step.max(axis=0) + row
        back.append(step.argmax(axis=0))
    label = int((delta + end).argmax())
    path = [label]
    for arg in reversed(back):
        label = int(arg[label])
        path.append(label)
    return path[::-1]


class OnnxTagger:
    """Tags every token of a sentence in one ONNX run; the tag is the argmax of the logits, or the Viterbi path
    when `tagger.json` has `decode: "viterbi"` or `"viterbi-local"` with `transitions`, `start` and `end`."""

    def __init__(self, model_path: str, config: dict):
        self.config = config
        self.labels: List[str] = config["labels"]
        self.extract = get_spec(config["features"]["name"])
        self.feature_params: dict = config["features"]["params"]
        self.wordpiece = config["features"]["name"] == WORDPIECE
        if self.wordpiece:
            params = dict(self.feature_params)
            self.tokenizer = load_tokenizer(os.path.join(os.path.dirname(model_path), params.pop("tokenizer")))
            self.feature_params = {"tokenizer": self.tokenizer, **params}
        # A probe run fails here, not at the first tag(), for a missing spec package or a bad param.
        try:
            self.extract(["probe"], **self.feature_params)
        except TypeError as e:
            raise ValueError(f"Feature params {self.feature_params} do not fit spec "
                             f"'{config['features']['name']}': {e}") from e
        for package in SPEC_PACKAGES.get(config["features"]["name"], ()):
            trained, installed = config["features"].get(package), version(package)
            if trained is None or trained.split(".")[:2] != installed.split(".")[:2]:
                LOG.warning("Model features were made with %s %s, %s is installed; tags can differ.",
                            package, trained, installed)
        self.path_scores = None
        self.local = config.get("decode") == "viterbi-local"
        if config.get("decode") in ("viterbi", "viterbi-local"):
            self.path_scores = tuple(np.asarray(config[k], np.float32) for k in ("transitions", "start", "end"))
        options = ort.SessionOptions()
        threads = os.environ.get("TUGATAGGER_ONNX_THREADS")
        if threads:
            options.intra_op_num_threads = options.inter_op_num_threads = int(threads)
        self.session = ort.InferenceSession(model_path, options, providers=["CPUExecutionProvider"])

    @classmethod
    def load(cls, model: str, revision: Optional[str] = None) -> "OnnxTagger":
        """Load a model, see `resolve_model`. `revision` pins a commit of the Hugging Face repo."""
        repo, folder = resolve_model(model)
        if repo is None:
            paths = {name: os.path.join(folder, name) for name in MODEL_FILES}
        else:
            from huggingface_hub import hf_hub_download

            def fetch(name):
                return hf_hub_download(repo_id=repo, filename=f"{folder}/{name}", revision=revision)

            paths = {"tagger.json": fetch("tagger.json")}
        with open(paths["tagger.json"], encoding="utf-8") as f:
            config = json.load(f)
        features = config["features"]
        if features["name"] == WORDPIECE:
            require_tokenizers()  # before the large model download
        if repo is not None:
            if features["name"] == WORDPIECE:
                fetch(features["params"]["tokenizer"])
            paths["model.onnx"] = fetch("model.onnx")
        return cls(paths["model.onnx"], config)

    def tag(self, sentence: str) -> List[Tuple[str, str]]:
        """One (surface token, UPOS) pair per token.

        The model trained on UD syntactic words, so each surface token is split first ("do" is
        "de o", "Vi-o" is "Vi o") and keeps the tag of its first word, as the rules engine does.
        """
        tokens = [m.group() for m in tokenize(sentence)]
        if not tokens:
            return []
        return tag_surface(tokens, self._tag_words)

    def _tag_words(self, words: List[str]) -> List[str]:
        ids = self.extract(words, **self.feature_params)
        if self.wordpiece:  # one run for each chunk of whole words; the first piece of a word gives its logits
            labels = []
            for chunk in ids:
                feed = {n: chunk[n][None] for n in ("input_ids", "attention_mask")}
                logits = self.session.run(["logits"], feed)[0][0][chunk["first"]]
                labels.extend(self.labels[i] for i in logits.argmax(axis=1))
            return labels
        if isinstance(ids, dict):  # a sequence model: one array for each named input, with a batch axis
            feed = {i.name: ids[i.name][None] for i in self.session.get_inputs()}
            logits = self.session.run(["logits"], feed)[0][0]
        else:
            logits = self.session.run(["logits"], {"features": ids})[0]
        if self.path_scores:
            return [self.labels[i] for i in viterbi(logits, *self.path_scores, local=self.local)]
        return [self.labels[i] for i in logits.argmax(axis=1)]
