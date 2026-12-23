# TugaTagger
<!-- agent-hint
covers: what the library does, how to install it, one quickstart, and the links into docs/
source: tugatagger/__init__.py, pyproject.toml
generated: no
verify: .venv/bin/python -m pytest -q tests/test_docs.py -k README
see: docs/index.md
-->

TugaTagger is a wrapper for Portuguese part-of-speech (POS) tagging. It gives one `tag()` method over several backends, so you can change the engine without changing your code.

## Install

```bash
uv pip install tugatagger
uv pip install "tugatagger[onnx]"             # the best model: 104 MB on first use
uv pip install "tugatagger[onnx,tugamorph]"   # adds the 18 MB morph-v1 model, for `model="linearsvc-morph-v1-clean"`
```

The core install has no NLP dependencies. Install an extra for each backend that you want. See [Quickstart](docs/quickstart.md) for the extras and their engines.

## Quickstart

```python
from tugatagger import TugaTagger

tagger = TugaTagger()
for word, pos in tagger.tag("Ela correu rapidamente."):
    print(f"{word} -> {pos}")
```

```text
Ela -> PRON
correu -> VERB
rapidamente -> ADV
. -> PUNCT
```

The output above is from an install with the `brill` extra or with tugamorph. A bare install uses the `rules` engine without tugamorph and gives `correu -> NOUN`.

The default engine is `auto`. It uses the published ONNX model of `TigreGotico/tugatagger-models` when it loads (the best model needs the `onnx` extra and downloads 104 MB on first use; when that model does not load, a small model needs tugamorph, or no extra package), else the Brill tagger when the `brill` extra is installed, else the `rules` engine. See [Advanced](docs/advanced.md) for the other engines.

## Documentation

| Page | What you get there |
| :--- | :--- |
| [Index](docs/index.md) | The reading order and a summary of every page. |
| [Quickstart](docs/quickstart.md) | Install, the first call, and the engines. |
| [API reference](docs/api.md) | The `TugaTagger` class, its methods and its tag set. |
| [Spans](docs/spans.md) | `analyze()`, the `Span` fields and the rules engine. |
| [ONNX models](docs/onnx.md) | The `onnx` engine, the model contract and the feature specs. |
| [Advanced](docs/advanced.md) | How to choose an engine, how `auto` falls back, and how to add a backend. |
| [Benchmarks](docs/benchmarks.md) | UPOS accuracy of every engine on the Portuguese treebanks. |
| [Homograph benchmark](docs/bifonia.md) | How often each tagger gives the correct tag to a word with two pronunciations. |
| [Tagset converters](docs/tagsets.md) | Conversion between native tagsets and UD. |

## Related projects

- [tugalex](https://github.com/TigreGotico/tugalex): the Portuguese lexicon for the `lexicon` engine.
- [tugamorph](https://github.com/TigreGotico/tugamorph): Portuguese morphological analysis, an optional extra.

## License

MIT.
