# tugatagger

One `TugaTagger.tag()` interface over several Portuguese POS taggers. Output is a list of `(token, UPOS)` tuples.

## Map

- `tugatagger/__init__.py`: the `TugaTagger` class, the closed-class table `_CLOSED`, the suffix table `_SUFFIX_RULES`, and `get_verb_tense`.
- `tugatagger/span.py`: the `Span` dataclass and the tokenizer.
- `tugatagger/rules.py`: the `rules` engine behind `analyze()`: readers in evidence order, then `CONTEXT_RULES`.
- `tugatagger/_data.py`: constant tables and the tugamorph loader.
- `tugatagger/onnx_engine.py`: `OnnxTagger`, the `onnx` engine. `tugatagger/features.py`: the versioned feature specs that models and training share.
- `tugatagger/version.py`: version source. Never edit it by hand. The release workflow bumps it.
- `tests/gold_pud.py`: 20 UD pt_pud sentences with verbatim UPOS, and the tokens each engine gets wrong.
- `tests/test_gold_pud.py`: one test per token per engine.
- `benchmarks/`: `datasets.py` (one `Dataset` entry per treebank), `run.py` (scores every engine, writes `results/<dataset>.json`), `report.py` (writes `docs/benchmarks.md` and the figure data). `docs/img/plot_benchmarks.py` draws the figure. `bifonia.py` and `bifonia_report.py` score the homograph sets, write `results/bifonia/` and draw the figure of `docs/bifonia.md`.
- `tugatagger/tagsets/`: one JSON file per tagset, each row with its documentation source, and `to_ud`/`from_ud` in `__init__.py`. `tugamorph_ud.json` maps the tugamorph verbal analysis to UD FEATS (`verb_feats`), and fills `Span.feats`.
- `docs/`: user documentation. `docs/index.md` is the entry point.

## Engines

`dummy` (heuristic, no dependency), `rules` (spans through `analyze()`), `lexicon` (tugalex), `brill` (baseline; on Bosque, which it trains on, it scores between rules and the ONNX models, on PUD it ties rules, see docs/benchmarks.md; brill-postagger, import name `brill_postaggers`), `spacy`, `stanza`, `onnx` (`onnx_engine.py`, features from `features.py`), and `auto`. `auto` uses the first ONNX model of `DEFAULT_MODELS` that loads (today the published morph-v1 model; a window-v1 model follows), else Brill when installed, else `rules`; it never uses spaCy. tugamorph, when installed, feeds the `_guess_pos` heuristic (used by `dummy` and `lexicon`) and the `rules` engine.

## Setup and test

```bash
uv venv && uv pip install -p .venv/bin/python --prerelease=allow -e ".[lexicon,tugamorph,brill,onnx,test]" pytest
.venv/bin/python -m pytest tests
```

## Rules

- All metadata is in `pyproject.toml`. Extras use floor pins on alphas.
- A homograph in `_CLOSED` has one tag. Choose it from UD counts and cite them in the comment.
- Expected values in tests come from the UD gold, never from the tagger tables.
- A token that an engine tags wrong is a strict xfail with its reason. Remove the mark when the engine is fixed.
- No bare `except`. Catch `ImportError` only where an optional backend loads.
- Docs: `tests/test_docs.py` runs every example of `README.md` and `docs/*.md` and checks each `text` block that follows it. A docs change runs `.venv/bin/python -m pytest -q tests/test_docs.py`.
- Do not change engine behaviour in a cleanup commit.
