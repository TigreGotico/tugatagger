# Quickstart
<!-- agent-hint
covers: installing TugaTagger, the first tag() call, and the engines that the engine argument selects
source: tugatagger/__init__.py:TugaTagger, pyproject.toml:project.optional-dependencies
generated: no
verify: .venv/bin/python -m pytest -q tests/test_docs.py -k quickstart
see: api.md
-->

TugaTagger gives you one Portuguese POS tagger interface, `TugaTagger`, over several backends. Every `tag()` call returns the same shape, whichever engine does the work.

## Install

```bash
uv pip install tugatagger                       # core: the "rules" and "dummy" engines
uv pip install "tugatagger[onnx]"               # adds the onnx engine
uv pip install "tugatagger[brill]"              # adds the brill engine
uv pip install "tugatagger[lexicon]"            # adds the lexicon engine (tugalex)
uv pip install "tugatagger[tugamorph]"          # adds tugamorph verbal analysis to the rules engine
uv pip install "tugatagger[spacy]"              # adds the spacy engine; then download a model:
python -m spacy download pt_core_news_lg
```

The core install has no NLP dependencies, so the `dummy` engine and the `rules` engine work with no extra. Install an extra only for a backend that you want.

## First call

`tag()` takes a sentence and returns a list of `(token, UPOS)` pairs. The engine is set when the tagger is created:

```python
from tugatagger import TugaTagger

tagger = TugaTagger(engine="dummy")
for word, pos in tagger.tag("Ela correu rapidamente."):
    print(f"{word:12} -> {pos}")
```

```text
Ela          -> PRON
correu       -> VERB
rapidamente  -> ADV
.            -> PUNCT
```

The tags follow the [Universal POS tags](https://universaldependencies.org/u/pos/) scheme. The `dummy` engine reads one word at a time, so it can tag a word wrongly when the context decides the tag. The `brill` engine reads the context, as shown below.

## Choose an engine

The `engine` argument takes one of eight values:

| Engine | Needs | Reads context | What it does |
| :--- | :--- | :--- | :--- |
| `auto` | nothing extra | yes | Uses the default ONNX model. Otherwise it uses `rules`. |
| `onnx` | `tugatagger[onnx]` and a model | yes | A trained ONNX model. See [ONNX models](onnx.md). |
| `brill` | `tugatagger[brill]` | yes | Transformation-based tagger. |
| `spacy` | `tugatagger[spacy]` and a model | yes | Statistical spaCy model, `pt_core_news_lg` by default. |
| `stanza` | `tugatagger[stanza]` | yes | Stanza neural pipeline for Portuguese. |
| `lexicon` | `tugatagger[lexicon]` | no | Lookup in the ambiguous-word table, then the heuristic. |
| `rules` | nothing extra | yes | Rule engine that returns spans. Uses tugamorph when installed. |
| `dummy` | nothing | no | Heuristic rules from suffixes and function words. |

The same sentence with the `brill` engine. This example needs `tugatagger[brill]`:

```python
from tugatagger import TugaTagger

print(TugaTagger(engine="brill").tag("O gato preto pulou o muro."))
```

```text
[('O', 'DET'), ('gato', 'NOUN'), ('preto', 'ADJ'), ('pulou', 'VERB'), ('o', 'DET'), ('muro', 'NOUN'), ('.', 'PUNCT')]
```

`auto` is the default. The same code runs with or without the `onnx` extra. Without a model, `auto` gives the tags of the `rules` engine.

## Next steps

- [API reference](api.md): the constructor, each method and the tag set.
- [Advanced](advanced.md): how to choose an engine and how `auto` falls back.

---
[Home](index.md) · [API reference →](api.md)
