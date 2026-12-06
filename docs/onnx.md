# ONNX models
<!-- agent-hint
covers: the onnx engine, the model contract (files, tensors, tagger.json keys), the window-v1 feature spec and the auto fallback
source: tugatagger/onnx_engine.py, tugatagger/features.py, tugatagger/__init__.py:TugaTagger.load_onnx_or_rules
generated: no
verify: .venv/bin/python -m pytest -q tests/test_onnx.py tests/test_docs.py -k onnx
see: advanced.md
-->

The `onnx` engine tags with a trained model in the ONNX format. One model file and one JSON file make a model. Each training architecture exports to the same contract, so one inference path runs all of them.

## Install

```bash
uv pip install "tugatagger[onnx]"
```

The `onnx` extra installs `onnxruntime`, `numpy` and `huggingface_hub`.

## Load a model

`model` is a local directory or a Hugging Face repo id. Give `revision` with a repo id, so that the files do not change under you.

```python no-run
from tugatagger import TugaTagger

local = TugaTagger(engine="onnx", model="path/to/model_dir")
hub = TugaTagger(engine="onnx", model="<org>/<repo>", revision="<commit sha>")
print(local.tag("O gato preto pulou o muro."))
```

The `onnx` engine loads in strict mode. A missing file, a missing extra or an unknown feature spec raises an error.

The tokens are the tokens of the `rules` engine, so the two engines split a sentence at the same boundaries. The engine runs the model one time for each sentence, and the tag of each token is the label with the highest logit.

## How `auto` uses ONNX

`auto` loads the `model` argument. Without it, `auto` loads `tugatagger.DEFAULT_MODEL` at `tugatagger.DEFAULT_REVISION`. When `DEFAULT_MODEL` is `None` and you give no `model`, `auto` uses the `rules` engine with no warning. No default model is published, so this is the result in every install.

When a model is set but does not load, `auto` logs one warning on the `tugatagger` logger and uses the `rules` engine. These causes give the fallback:

- `onnxruntime` or another package of the `onnx` extra is not installed.
- A model file is missing or corrupt, `tagger.json` is not valid, or the Hugging Face download fails, for example offline.
- `tagger.json` names a feature spec that the package does not know.

`auto` does not use Brill or spaCy. Use `engine="brill"` or `engine="spacy"` to tag with them.

## Model contract

A model directory has two files.

### `model.onnx`

| Tensor | Name | Type | Shape |
| :--- | :--- | :--- | :--- |
| Input | `features` | `int64` | `[n_tokens, n_slots]` |
| Output | `logits` | `float32` | `[n_tokens, n_labels]` |

Each cell of `features` is a hashed feature id in `[0, dim)`. Column `k` of `logits` is the score of `labels[k]`.

### `tagger.json`

| Key | Content |
| :--- | :--- |
| `labels` | The UPOS tags, in the order of the `logits` columns. |
| `features` | `{"name": <spec name>, "params": {...}}`. The loader calls the spec with these parameters. |
| `trained_on` | The dataset, its UD release, the split and the seed. |
| `metrics` | The scores of the model, for example UPOS accuracy for each test set. |
| `data_terms` | The licence and the terms of use of the training data. |

The engine reads `labels` and `features`. The other keys are for people who choose a model.

## Feature specs

`tugatagger/features.py` holds the feature specs. The training scripts import the same module, so a model sees the same features in training and in use. A spec name is a version: a change to the output of a spec needs a new name.

`window-v1` gives 20 slots for each token. Its one parameter is `dim`. The slots are:

| Slots | Feature |
| :--- | :--- |
| 0 | A bias feature that is the same for all tokens. |
| 1–5 | The lowercase words at positions −2 to +2. Padding marks the sentence edges. |
| 6–9 | The prefixes of the lowercase word, 1 to 4 characters. |
| 10–13 | The suffixes of the lowercase word, 1 to 4 characters. |
| 14 | The word shape: `X` for an uppercase letter, `x` for a lowercase letter, `d` for a digit, with each run of one class as one character. `Lisboa` gives `Xx`. |
| 15–17 | The flags: the word is all digits, the word has no letter or digit, the word is in title case. |
| 18–19 | The token is the first token, the token is the last token. |

Each slot is the string `<name>=<value>`. Its id is the CRC-32 of the UTF-8 bytes, modulo `dim`. CRC-32 gives the same id in every process. The Python `hash()` function does not, because Python randomises it for each process.

```python
from tugatagger.features import window_v1

print(window_v1(["Lisboa", "é", "bonita", "."], dim=1000).shape)
```

```text
(4, 20)
```

---
[← Spans](spans.md) · [Home](index.md) · [Advanced →](advanced.md)
