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
uv pip install "tugatagger[onnx,tugamorph]"     # the recommended install: onnx engine and morph-v1 models
uv pip install "tugatagger[lexicon]"            # adds the lexicon engine (tugalex)
uv pip install "tugatagger[tugamorph]"          # adds tugamorph verbal analysis to the rules engine
uv pip install "tugatagger[brill]"              # adds the brill engine, a baseline and the `auto` fallback
uv pip install "tugatagger[spacy]"              # adds the spacy engine; then download a model:
python -m spacy download pt_core_news_lg
```

The core install has no NLP dependencies, so the `dummy` engine and the `rules` engine work with no extra. Install an extra only for a backend that you want.

## First call

`tag()` takes a sentence and returns a list of `(token, UPOS)` pairs. The default engine is `auto`:

```python
from tugatagger import TugaTagger

tagger = TugaTagger()
for word, pos in tagger.tag("Ela correu rapidamente."):
    print(f"{word:12} -> {pos}")
```

```text
Ela          -> PRON
correu       -> VERB
rapidamente  -> ADV
.            -> PUNCT
```

This output is from an install with the `brill` extra or with tugamorph. A bare install gives `correu -> NOUN`.

The tags follow the [Universal POS tags](https://universaldependencies.org/u/pos/) scheme. The `dummy` engine reads one word at a time, so it can tag a word wrongly when the context decides the tag. The `rules` engine knows more function words, as shown below.

## Choose an engine

The `engine` argument takes one of eight values:

| Engine | Needs | Reads context | What it does |
| :--- | :--- | :--- | :--- |
| `auto` | nothing extra | yes | Recommended. A `morph-v1` ONNX model when tugamorph is installed, else a `window-v1` model, else `brill` when the `brill` extra is installed, else `rules`. `DEFAULT_MODELS` holds the published `morph-v1` model of `TigreGotico/tugatagger-models`, which `auto` loads when tugamorph and the `onnx` extra are installed. Without them, `auto` uses `brill` with the extra and `rules` without it. See [ONNX models](onnx.md#the-published-models). |
| `onnx` | `tugatagger[onnx]` and a model | yes | A trained ONNX model. See [ONNX models](onnx.md). |
| `rules` | nothing extra | yes | Rule engine that returns spans. Uses tugamorph when installed. |
| `spacy` | `tugatagger[spacy]` and a model | yes | Statistical spaCy model, `pt_core_news_lg` by default. |
| `stanza` | `tugatagger[stanza]` | yes | Stanza neural pipeline for Portuguese. |
| `brill` | `tugatagger[brill]` | yes | Baseline: a Brill tagger. On Bosque, which it trains on, it scores 91.02%, between `rules` (79.44%) and `onnx:linearsvc` (94.87%). On PUD it scores 85.41%, above `rules` (79.69%) and below `onnx:linearsvc` (90.72%), with 11 unaligned tokens, the same as `rules`. |
| `lexicon` | `tugatagger[lexicon]` | no | Lookup in the ambiguous-word table, then the heuristic. |
| `dummy` | nothing | no | Heuristic rules from suffixes and function words. |

A sentence with a preposition that the `dummy` engine tags wrongly, tagged with the `rules` engine:

```python
from tugatagger import TugaTagger

print(TugaTagger(engine="rules").tag("Vou ao mercado comprar pão."))
```

```text
[('Vou', 'VERB'), ('ao', 'ADP'), ('mercado', 'ADJ'), ('comprar', 'VERB'), ('pão', 'NOUN'), ('.', 'PUNCT')]
```

The output has tugamorph installed. Without it, `rules` tags `Vou` as `NOUN` and `mercado` as `NOUN`. The `rules` engine tags `ao` correctly as `ADP`, but it tags `mercado` as `ADJ`, which is wrong. Issue #83 tracks it.

`auto` is the default. The same code runs with or without the `onnx` extra. Without a loadable model, `auto` gives the tags of the `brill` engine when the `brill` extra is installed, else the tags of the `rules` engine. With `brill`, `auto` returns UPOS tags only: `analyze()`, lemmas and features always come from `rules`.

## Next steps

- [API reference](api.md): the constructor, each method and the tag set.
- [Advanced](advanced.md): how to choose an engine and how `auto` falls back.

---
[Home](index.md) · [API reference →](api.md)
