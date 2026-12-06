# Advanced
<!-- agent-hint
covers: how to choose an engine, how auto falls back, how the heuristic tagger and the lexicon engine tag a token, and how to add a backend
source: tugatagger/__init__.py:TugaTagger.load_onnx_or_rules, tugatagger/__init__.py:_guess_pos, tugatagger/data/ambiguous_pos.json
generated: no
verify: .venv/bin/python -m pytest -q tests/test_docs.py -k advanced
see: benchmarks.md
-->

This page covers the trade-offs between the engines, the rules that the `dummy` engine applies, and how to add a backend.

## Choosing an engine

All backends return the same `(token, tag)` pairs. The choice depends on accuracy, speed and what you can install.

| Engine | Dependency | Reads context | Notes |
| :--- | :--- | :--- | :--- |
| `auto` | none | yes | Recommended. A `morph-v1` ONNX model when tugamorph is installed, else a `window-v1` model, else Brill when the `brill` extra is installed, else the rules engine. `DEFAULT_MODELS` holds the published `morph-v1` model of `TigreGotico/tugatagger-models`, which `auto` loads when tugamorph and the `onnx` extra are installed. Without them, `auto` uses Brill with the extra and the rules engine without it. See [ONNX models](onnx.md#the-published-models). |
| `onnx` | `onnxruntime`, `numpy`, `huggingface_hub` | yes | A trained ONNX model. See [ONNX models](onnx.md). |
| `rules` | none | yes | Rule engine that returns spans. Always available. |
| `spacy` | `spacy` and a model | yes | Statistical model. The heaviest install. |
| `lexicon` | `tugalex` | no | Lookup in the ambiguous-word table, then the heuristic. |
| `dummy` | none | no | Heuristic rules. Always available. |
| `brill` | `brill-postagger` | yes | Baseline: a Brill tagger. On Bosque, which it trains on, it scores 91.02%, between `rules` (79.44%) and `onnx:linearsvc` (94.87%). On PUD it scores 85.41%, above `rules` (79.69%) and below `onnx:linearsvc` (90.72%), with 11 unaligned tokens, the same as `rules`. |

A short sentence shows the difference. The `dummy` engine tags the preposition `ao` as a noun, which is wrong. The `rules` engine tags it as `ADP`. Both engines tag `mercado` as an adjective, which is wrong, because the `rules` engine reads only the local context, the neighbouring words:

```python
from tugatagger import TugaTagger

sentence = "Vou ao mercado comprar pão."
print(TugaTagger(engine="dummy").tag(sentence))
print(TugaTagger(engine="rules").tag(sentence))
```

```text
[('Vou', 'VERB'), ('ao', 'NOUN'), ('mercado', 'ADJ'), ('comprar', 'VERB'), ('pão', 'NOUN'), ('.', 'PUNCT')]
[('Vou', 'VERB'), ('ao', 'ADP'), ('mercado', 'ADJ'), ('comprar', 'VERB'), ('pão', 'NOUN'), ('.', 'PUNCT')]
```

The output has tugamorph installed. Without it, the `dummy` engine tags `Vou` as `PROPN` and `mercado` as `NOUN`, and the `rules` engine tags `Vou` and `mercado` as `NOUN`.

## How `auto` falls back

`auto` tries to load the default ONNX model when the tagger is created. The order is a `morph-v1` ONNX model, a `window-v1` ONNX model, the Brill tagger, then the rules engine. When no model is set, `auto` uses Brill when the `brill` extra is installed, else the rules engine. When a model is set but does not load, `auto` logs one warning and goes to the next step. When `brill-postagger` or `nltk` is not installed (`ImportError`), `auto` logs a debug message and uses the rules engine. When Brill fails with `OSError`, `pickle.UnpicklingError`, `EOFError`, `AttributeError` or `LookupError`, `auto` logs one warning and uses the rules engine. A missing optional package for an ONNX model logs only a debug message. With Brill, `auto` returns UPOS tags only: `analyze()`, lemmas and features always come from the rules engine. The same code runs in every environment:

```python
from tugatagger import TugaTagger

tagger = TugaTagger()
print(tagger.tag("Ela correu rapidamente."))
```

```text
[('Ela', 'PRON'), ('correu', 'VERB'), ('rapidamente', 'ADV'), ('.', 'PUNCT')]
```

The output above is from the published `morph-v1` model when tugamorph and the `onnx` extra are installed (the first call downloads it), from Brill when only the `brill` extra is installed, and from the rules engine otherwise. With the rules engine and no tugamorph, `correu` is `NOUN`. `auto` does not use `spacy`. [ONNX models](onnx.md) lists each cause of the fallback.

## The heuristic tagger

The `dummy` engine and the unknown-word path of the lexicon engine run `_guess_pos`. It is a context-free rule cascade that tags one token at a time:

1. **Punctuation.** A token that is not alphanumeric is `PUNCT`.
2. **Numbers.** An all-digit token is `NUM`.
3. **Closed-class table.** A small table of function words maps `o/a/os/as` to `DET`, `de/em/com/para` to `ADP`, `e/mas/ou` to `CCONJ`, `que/se` to `SCONJ`, `eu/ele/ela` to `PRON`, `é/foi/ser/ter` to `AUX`, and `não/sim/muito/mais` to `ADV`.
4. **Suffix morphology.** The endings apply, longest first. `-mente` gives `ADV`. `-ando`, `-endo`, `-indo`, `-aram`, `-eram`, `-iram`, `-ava`, `-ria`, `-ar`, `-er` and `-ir` give `VERB`. `-ção`, `-são`, `-dade`, `-ismo`, `-ista` and `-dor` give `NOUN`. `-oso`, `-osa`, `-vel` and `-al` give `ADJ`. A suffix applies only when the word is longer than the suffix, so `lar` keeps its tag.
5. **Capitalization.** A title-case token is `PROPN`, even at the start of a sentence: `Lisboa` and `Gato` are `PROPN`.
6. **Fallback.** Any other token is `NOUN`.

When tugamorph is installed, step 4 uses its verbal and suffix analysis before the suffix table. The cascade reads one token at a time, so it cannot use the context. Use `auto`, `rules` or `spacy` when the context matters.

## The lexicon engine

`tag_lexicon` lowercases the sentence and splits the final `.`, `!` and `?` into their own tokens. A token in the ambiguous-word table takes the first tag that the table lists for it, without a context check. The table is `tugatagger/data/ambiguous_pos.json`. It maps 27 words to the UPOS values that they can take, and each entry names its source:

```python
import json
from importlib.resources import files

table = json.loads(files("tugatagger").joinpath("data/ambiguous_pos.json").read_text(encoding="utf-8"))
print(table["para"]["upos"])
```

```text
['ADP', 'VERB']
```

The `lexicon` engine picks `ADP` for `para`, the first listed value. The table ships with the package, so the rules engine uses it with or without `tugalex`. Every other token goes to `_guess_pos`.

## Comparing engines

The shared interface makes engine comparison a loop. Build each tagger that loads, run it on the same sentence, and print the tags:

```python
from tugatagger import TugaTagger

sentence = "O gato preto pulou o muro."
results = {}
for engine in ("dummy", "lexicon", "rules", "spacy"):
    try:
        results[engine] = TugaTagger(engine=engine).tag(sentence)
    except Exception:
        pass  # the backend does not load in this environment

for engine, tags in results.items():
    print(engine, tags)
```

```text
dummy [('O', 'DET'), ('gato', 'NOUN'), ('preto', 'NOUN'), ('pulou', 'VERB'), ('o', 'DET'), ('muro', 'NOUN'), ('.', 'PUNCT')]
lexicon [('o', 'DET'), ('gato', 'NOUN'), ('preto', 'NOUN'), ('pulou', 'VERB'), ('o', 'DET'), ('muro', 'NOUN'), ('.', 'PUNCT')]
rules [('O', 'DET'), ('gato', 'NOUN'), ('preto', 'NOUN'), ('pulou', 'VERB'), ('o', 'DET'), ('muro', 'NOUN'), ('.', 'PUNCT')]
```
The output has tugamorph installed. Without it, the `dummy` and `rules` engines tag `pulou` as `NOUN`.


The `lexicon` engine lowercases the sentence, so its first token is `o`. The `spacy` engine is absent from the output because spaCy is not installed in the test environment. [examples/05_benchmark_engines.py](../examples/05_benchmark_engines.py) runs the same comparison as a script.

## Adding a backend

To add a tagger, for example one from NLTK or Stanza:

1. Add a `tag_<name>` method that returns `List[Tuple[str, str]]`.
2. Add a `load_<name>(strict=True)` loader, and call it from `__init__` for the matching `engine` value. 
3. Register `tag_<name>` in the `engines` dictionary of `tag()`.

---
[← ONNX models](onnx.md) · [Home](index.md) · [Benchmarks →](benchmarks.md)
