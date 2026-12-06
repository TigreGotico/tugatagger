# TugaTagger documentation
<!-- agent-hint
covers: the reading order of the docs and one line for each page
source: docs/
generated: no
verify: .venv/bin/python -m pytest -q tests/test_docs.py -k index
see: ../README.md
-->

TugaTagger gives one interface, `TugaTagger.tag()`, over several Portuguese part-of-speech taggers. On the Bosque treebank, the `brill` engine reaches 91.15% UPOS accuracy.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/benchmarks-dark.svg">
  <img alt="UPOS accuracy of the best engine per dataset, from 66.0% on dantestocks to 94.1% on floresta-bosque pt-BR" src="img/benchmarks.svg">
</picture>

## Quickstart

```python
from tugatagger import TugaTagger

print(TugaTagger(engine="dummy").tag("Ela correu rapidamente."))
```

```text
[('Ela', 'PRON'), ('correu', 'VERB'), ('rapidamente', 'ADV'), ('.', 'PUNCT')]
```

## Pages

| Page | What you get there |
| :--- | :--- |
| [Quickstart](quickstart.md) | Install an extra, make the first call, and pick an engine. |
| [API reference](api.md) | The constructor, the tagging methods and the tag set. |
| [Spans](spans.md) | `analyze()`, the fields of a `Span` and the evidence for each tag. |
| [ONNX models](onnx.md) | The `onnx` engine, the model contract and the feature specs. |
| [Advanced](advanced.md) | How to choose an engine, how `auto` falls back and how to add a backend. |
| [Benchmarks](benchmarks.md) | UPOS accuracy of every engine on the open Portuguese treebanks. |
| [Tagset converters](tagsets.md) | Conversion between eight native Portuguese tagsets and UD. |
