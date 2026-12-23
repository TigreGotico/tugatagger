# TugaTagger documentation
<!-- agent-hint
covers: the reading order of the docs and one line for each page
source: docs/
generated: no
verify: .venv/bin/python -m pytest -q tests/test_docs.py -k index
see: ../README.md
-->

TugaTagger gives one interface, `TugaTagger.tag()`, over several Portuguese part-of-speech taggers. The default engine, `auto`, uses the published ONNX model when it loads (it needs tugamorph and the `onnx` extra, and it downloads the model on first use). Without a model it uses the Brill tagger when the `brill` extra is installed, and the `rules` engine otherwise. On UD Portuguese PUD, Brill reaches 85.41% UPOS accuracy and `rules` reaches 79.69% (81.69% with tugamorph and tugalex). The trained `onnx:linearsvc` model reaches 90.72% on the same set, which is not in its training data.

![UPOS accuracy of the best engine per dataset, from 66.0% on dantestocks to 94.1% on floresta-bosque pt-BR](img/benchmarks.png)

## Quickstart

```python
from tugatagger import TugaTagger

print(TugaTagger().tag("Ela correu rapidamente."))
```

```text
[('Ela', 'PRON'), ('correu', 'VERB'), ('rapidamente', 'ADV'), ('.', 'PUNCT')]
```

This output is from an install with the `brill` extra or with tugamorph. A bare install gives `NOUN` for `correu`.

## Pages

| Page | What you get there |
| :--- | :--- |
| [Quickstart](quickstart.md) | Install an extra, make the first call, and pick an engine. |
| [API reference](api.md) | The constructor, the tagging methods and the tag set. |
| [Spans](spans.md) | `analyze()`, the fields of a `Span` and the evidence for each tag. |
| [ONNX models](onnx.md) | The `onnx` engine, the model contract and the feature specs. |
| [Advanced](advanced.md) | How to choose an engine, how `auto` falls back and how to add a backend. |
| [Benchmarks](benchmarks.md) | UPOS accuracy of every engine on the open Portuguese treebanks. |
| [Homograph benchmark](bifonia.md) | How often each tagger gives the correct tag to a word with two pronunciations. |
| [Tagset converters](tagsets.md) | Conversion between eight native Portuguese tagsets and UD. |
