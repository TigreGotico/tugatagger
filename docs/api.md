# API reference
<!-- agent-hint
covers: the TugaTagger class, its constructor, its tagging and loader methods, and the tag set
source: tugatagger/__init__.py:TugaTagger, tugatagger/span.py:Span
generated: no
verify: .venv/bin/python -m pytest -q tests/test_docs.py -k api
see: spans.md
-->

Everything is in one class, `TugaTagger`, which you import from the package root.

```python
from tugatagger import TugaTagger
```

## `TugaTagger(engine="auto", spacy_model="pt_core_news_lg", stanza_lang="pt", model=None, revision=None)`

Create a tagger that uses one backend. `engine` takes one of `"auto"`, `"onnx"`, `"brill"`, `"spacy"`, `"stanza"`, `"lexicon"`, `"rules"` or `"dummy"`.

| Parameter | Type | Default | Meaning |
| :--- | :--- | :--- | :--- |
| `engine` | `str` | `"auto"` | The backend. See the list above. |
| `spacy_model` | `str` | `"pt_core_news_lg"` | The spaCy model. It loads only for the `spacy` engine. |
| `stanza_lang` | `str` | `"pt"` | The language code of the Stanza pipeline. |
| `model` | `str` | `None` | An ONNX model directory or Hugging Face repo id, for `onnx` and `auto`. |
| `revision` | `str` | `None` | The commit of the Hugging Face repo of `model`. |

The constructor loads the backend that `engine` names:

- `"onnx"`, `"spacy"`, `"brill"`, `"stanza"` and `"lexicon"` load in strict mode. A load failure raises an error.
- `"auto"` loads `model`, else the first model in `DEFAULT_MODELS` that loads, as ONNX. When no model loads, it loads Brill, and when Brill does not load either, it uses the rules engine. See [ONNX models](onnx.md).
- `"rules"` loads tugalex in non-strict mode, when it is installed.
- `"dummy"` loads nothing.

```python
from tugatagger import TugaTagger

print(TugaTagger().engine)
print(TugaTagger(engine="brill").engine)
```

```text
auto
brill
```

Use `engine="spacy"` with a spaCy model installed, for example:

```python no-run
TugaTagger(engine="spacy", spacy_model="pt_core_news_sm")
```

## `tag(sentence: str) -> List[Tuple[str, str]]`

Tag a sentence with the configured engine. The result is a list of `(token, UPOS)` tuples. The method raises `ValueError` when `engine` is not one of the eight names.

```python
from tugatagger import TugaTagger

print(TugaTagger(engine="dummy").tag("Lisboa é uma cidade."))
```

```text
[('Lisboa', 'PROPN'), ('é', 'AUX'), ('uma', 'DET'), ('cidade', 'NOUN'), ('.', 'PUNCT')]
```

`tag()` calls the method for the configured engine. Those methods are public too, so you can call several engines on one instance.

## `analyze(text: str) -> List[Span]`

Split `text` into tokens and tag each token with the rules engine. Each `Span` has `text`, `start`, `end`, `upos`, `lemma`, `features`, `source` and `feats`. See [Spans](spans.md).

```python
from tugatagger import TugaTagger

print(TugaTagger(engine="rules").analyze("Eu falo")[1])
```

```text
Span(text='falo', start=3, end=7, upos='VERB', lemma=None, features={'rule': 'subject_pronoun_verb'}, source='context', feats={})
```

The output above has tugamorph installed. Without it, `falo` is a `NOUN` with `source='default'`. See [Spans](spans.md) for both outputs.

## Per-engine methods

Each method returns the same `List[Tuple[str, str]]` shape as `tag()`.

### `tag_auto(sentence)`

Tags with the ONNX model when it loaded. Otherwise it tags with the Brill tagger when that loaded, and else returns `tag_rules(sentence)`, so the method runs without the optional packages. The Brill and ONNX paths return UPOS tags only: `analyze()`, lemmas and features always come from the rules engine.

### `tag_onnx(sentence)`

Tags with the ONNX model. It needs the `onnx` extra. See [ONNX models](onnx.md).

### `tag_brill(sentence)`

Tags with the Brill transformation-based tagger, a baseline and the `auto` fallback. On Bosque, which it trains on, it scores 91.02%, between `rules` (79.44%) and `onnx:linearsvc` (94.87%). On PUD it scores 85.41%, above `rules` (79.69%) and below `onnx:linearsvc` (90.72%), with 11 unaligned tokens, the same as `rules`. It tags the tokens of `tugatagger.span.tokenize`. It needs the `brill` extra. The model loads on the first call when the tagger is not already loaded.

### `tag_spacy(sentence)`

Tags with the spaCy model. It returns `(token.text, token.pos_)` for each token. The model loads with the `ner` and `parser` pipes disabled. It needs the `spacy` extra and a downloaded model.

### `tag_lexicon(sentence)`

Lowercases the sentence and splits the final `.`, `!` and `?` into their own tokens. Each token in the ambiguous-word table gets the first tag that the table lists. Other tokens get the heuristic tag from `_guess_pos`.

### `tag_rules(sentence)`

Returns `(span.text, span.upos)` for each span of `analyze(sentence)`.

### `tag_dummy(sentence)`

A class method, so you can call it without an instance. It splits the sentence with the same tokenizer as the rules engine and tags each token with the heuristic `_guess_pos`. It needs no optional package.

```python
from tugatagger import TugaTagger

print(TugaTagger.tag_dummy("Ela correu rapidamente."))
```

```text
[('Ela', 'PRON'), ('correu', 'VERB'), ('rapidamente', 'ADV'), ('.', 'PUNCT')]
```

The output has tugamorph installed. Without it, `correu` is `NOUN`.

## Loader methods

Call a loader method to load a backend after construction, for example to change the spaCy model. Each method takes `strict`. With `strict=True`, a load error raises. With `strict=False`, a failed load leaves the backend unloaded.

| Method | Signature |
| :--- | :--- |
| `load_spacy` | `load_spacy(spacy_model="pt_core_news_lg", strict=True)` |
| `load_brill` | `load_brill(strict=True)` |
| `load_lexicon` | `load_lexicon(strict=True)` |

```python no-run
from tugatagger import TugaTagger

tagger = TugaTagger(engine="dummy")
tagger.load_spacy("pt_core_news_sm")
```

## The tag set

The tags follow the Universal POS scheme. The heuristic and lexicon engines emit these values:

`ADJ` `ADP` `ADV` `AUX` `CCONJ` `DET` `NOUN` `NUM` `PRON` `PROPN` `PUNCT` `SCONJ` `VERB`

The spaCy and Brill engines emit the tags of the model that they load. The standard Portuguese models use the Universal POS tags.

---
[← Quickstart](quickstart.md) · [Home](index.md) · [Spans →](spans.md)
