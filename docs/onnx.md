# ONNX models
<!-- agent-hint
covers: the onnx engine, the model contract (files, tensors, tagger.json keys), the window-v1, morph-v1 and lex-v1 feature specs, featurization speed and the auto fallback chain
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

Set the environment variable `TUGATAGGER_ONNX_THREADS` to a number to set the intra-op and inter-op thread counts of the ONNX session; without it, `onnxruntime` chooses.

## Load a model

`model` is a local directory or a Hugging Face repo id. Give `revision` with a repo id, so that the files do not change under you.

```python no-run
from tugatagger import TugaTagger

local = TugaTagger(engine="onnx", model="path/to/model_dir")
hub = TugaTagger(engine="onnx", model="<org>/<repo>", revision="<commit sha>")
print(local.tag("O gato preto pulou o muro."))
```

The `onnx` engine loads in strict mode. A missing file, a missing extra or an unknown feature spec raises an error.

The tokens are the tokens of the `rules` engine, so the two engines split a sentence at the same boundaries. The model trained on UD syntactic words, so the engine splits each surface token into syntactic words before it builds the features: a contraction ("do" is "de o") and a verb with enclitics ("Vi-o" is "Vi o", "dei-lho" is "dei lhe o"). The split table is `tugatagger/data/contractions.json`, and `tugatagger.span.split_words` applies it. The output keeps one pair for each surface token, and the tag is the tag of the first syntactic word, as in the `rules` engine: `do` is `ADP`, `Vi-o` is `VERB`. "nos" stays one word, a pronoun. The split ignores context, so a verb that looks like a contraction ("não consigo", "o pelo do gato") is split as a contraction. The engine runs the model one time for each sentence, and the tag of each token is the label with the highest logit.

## How `auto` uses ONNX

`auto` loads the `model` argument. Without it, `auto` tries the models in `tugatagger.DEFAULT_MODELS` in order. Each item is a pair of a Hugging Face repo id and a pinned revision. The order is:

1. A `morph-v1` model. It loads only when `tugamorph` is installed.
2. A `window-v1` model. It needs no `tugamorph`.
3. The Brill tagger, when no model loads and the `brill` extra is installed.
4. The `rules` engine, when nothing above loads.

`auto` uses the first model that loads. `DEFAULT_MODELS` holds one model, a `morph-v1` model, so `auto` uses it when `onnxruntime`, `huggingface_hub` and `tugamorph` are installed. Without them, `auto` uses Brill when the `brill` extra is installed, else the `rules` engine, with no warning. A `window-v1` model for installs without `tugamorph` is not yet in the list.

### The published models

The repo is `TigreGotico/tugatagger-models`. Each model is a branch, and `DEFAULT_MODELS` pins the commit, not the branch:

| Branch | Commit | Size | Features |
| :--- | :--- | :--- | :--- |
| `linearsvc-morph-v1-clean` | `031fc40fca9ec54e4e24391e0ec03345f62253a7` | 18 MB | `morph-v1`, needs `tugamorph` |
| `linearsvc-morph-v1-clean-2e16-int16` | `6fa2ad602467b3e9817757f8bc3e2ba2494391e1` | 2.2 MB | `morph-v1`, int16 weights, needs `tugamorph` |

`auto` loads the first one. To load the small one, give `model` and `revision`:

```python no-run
from tugatagger import TugaTagger

tagger = TugaTagger("auto", model="TigreGotico/tugatagger-models",
                    revision="6fa2ad602467b3e9817757f8bc3e2ba2494391e1")
```

The first load downloads the model to the Hugging Face cache. When the download fails, for example offline, `auto` logs one warning and falls back to Brill or `rules`.

Data terms: the training data includes Mac-Morpho and Tycho Brahe. Tycho Brahe allows academic and pedagogic use only, with no commercial use and no redistribution, and the commercial terms of Mac-Morpho are not verified, so check them before a commercial use. The `data_terms` key of each `tagger.json` lists the terms, and its `non_commercial_note` key names these datasets.

A missing optional package is not an error for a default model. When `onnxruntime` or `tugamorph` is not installed, `auto` logs a debug message and tries the next item. Any other failure logs one warning for that model, and `auto` tries the next item. These causes give a warning:

- A model file is missing or corrupt, `tagger.json` is not valid, or the Hugging Face download fails, for example offline.
- `tagger.json` names a feature spec that the package does not know, or parameters that the spec does not accept.

When you give `model`, every failure logs one warning, a missing package too, and `auto` goes to Brill, then the `rules` engine.

A missing `brill-postagger` or `nltk` is a debug message. These Brill load failures log one warning, and `auto` uses the `rules` engine: `OSError`, `pickle.UnpicklingError`, `EOFError`, `AttributeError` and `LookupError`. `auto` does not use spaCy. Use `engine="spacy"` to tag with it.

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
| `features` | `{"name": <spec name>, "params": {...}}`. The loader calls the spec with these parameters on a probe sentence, so a bad parameter fails at load. A `morph-v1` model also has the key `"tugamorph"`, the `tugamorph` version of the training run. |
| `trained_on` | The dataset, its UD release, the split and the seed. |
| `metrics` | The scores of the model, for example UPOS accuracy for each test set. |
| `data_terms` | The licence and the terms of use of the training data. |

| `decode` | Optional. `"viterbi"` makes the engine choose the label path with the highest score, with `transitions` (`[n_labels, n_labels]`, row = previous label), `start` and `end` (`[n_labels]`), all in the order of `labels`. The score of a path is the sum of its logits, its transitions, the start score of its first label and the end score of its last label. `"viterbi-local"` is the same with each step normalised over the next label (a locally normalised chain, the MEMM): the score of a step is its transition plus its logits, less the log-sum-exp of that sum over the next label. Without `decode`, the tag of a token is the argmax of its logits. |

The engine reads `labels`, `features`, `decode` and the path scores. The other keys are for people who choose a model.

## Feature specs

`tugatagger/features.py` holds the feature specs. The training scripts import the same module, so a model sees the same features in training and in use. A spec name is a version: a change to the output of a spec needs a new name.

### `window-v1`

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

### `morph-v1`

`morph-v1` gives 30 slots for each token. Its one parameter is `dim`. Slots 0–19 are the slots of `window-v1`. Slots 20–29 come from the `tugamorph` analysis of each word form:

| Slot | Feature |
| :--- | :--- |
| 20 | The candidate UPOS set of the word at position −1, for example `NOUN\|VERB`. Padding marks the sentence start. |
| 21 | The candidate UPOS set of the word. |
| 22 | The candidate UPOS set of the word at position +1. Padding marks the sentence end. |
| 23 | The lemma of the word. |
| 24 | The gender: `Masc`, `Fem` or `none`. |
| 25 | The number: `Sing`, `Plur` or `none`. |
| 26 | The person and number of a verb reading, for example `3sg`, or `none`. |
| 27 | The `tugamorph` tense and mood value, for example `pret_perf`, `participle` or `infinitive`, or `none`. |
| 28 | The word is known: `tugamorph` found a lemma, a verb reading, a suffix or a tag other than its `NOUN` default. |
| 29 | The candidate UPOS set and the last 3 characters of the word, as one value. |

The candidate UPOS set is the `tugamorph` tag of the word, plus `VERB` when `tugamorph` also finds a verb reading. `tugamorph` gives one tag for each word, so the set has one or two tags. `tugamorph` gives no gender for a noun or an adjective. For a participle, the gender comes from `tugamorph`. For a noun, an adjective, a proper noun, a determiner or a pronoun, it comes from the ending of the singular: `-a` gives `Fem`, `-o` gives `Masc`. A field with no value is `none`, so the slot count does not change.

`morph-v1` needs `tugamorph`:

```bash
uv pip install "tugatagger[onnx,tugamorph]"
```

Without `tugamorph`, a `morph-v1` model does not load. The `tugamorph` analysis can change between versions, so the ids can change too. When the major or minor version of the installed `tugamorph` is not the version in `tagger.json`, the loader logs one warning.

### `lex-v1`

`lex-v1` gives 37 slots for each token. Its one parameter is `dim`. Slots 0–29 are the slots of `morph-v1`. Slots 30–36 hold the ambiguity class of a word: the sorted set of UPOS tags that the `tugalex` lexicon allows for the lower-case word form, for example `ADP|VERB` for `para`, or `none` for a word with no entry. The class comes from the lexicon only, never from a treebank:

| Slot | Feature |
| :--- | :--- |
| 30–34 | The class of the word at position −2, −1, 0, +1 and +2. Padding marks the sentence edges. |
| 35 | The class of the word and the class of the next word, as one value. |
| 36 | The class of the previous word and the class of the word, as one value. |

A class holds the readings of `tugatagger/data/ambiguous_pos.json` (made from `tugalex`), `NOUN` for a word with a listed noun gender or a source verb, `PROPN` for a toponym or a given name, `VERB` for an infinitive with deverbal nouns, and `NOUN` and `ADJ` for a gentilic.

`lex-v1` needs `tugamorph` and `tugalex`:

```bash
uv pip install "tugatagger[onnx,tugamorph,lexicon]"
```

Without one of them, a `lex-v1` model does not load. `tagger.json` holds the version of both packages, and the loader logs one warning for each package whose major or minor version differs.

### `chars-v1` and `chars-morph-v1`

These specs are for recurrent models. They give named arrays, not one `features` array, and the model has one input for each name. `chars` is int64 `[n_tokens, 24]`: the id of each char of the word (2 plus its index in the `chars` vocabulary of the model, 1 for an unknown char, 0 for padding), cut to 24 chars. `words` is int64 `[n_tokens]`: the CRC-32 of the lower-case word, modulo `dim`. `chars-morph-v1` adds `morph`, int64 `[n_tokens, 30]`, the ids of `morph-v1`, and needs `tugamorph` as `morph-v1` does. The params are `dim` and `chars`. The model takes a leading batch axis on each input and gives `logits` `[batch, n_tokens, n_labels]`. The engine feeds a batch of one sentence.

### `wordpiece-v1`

This spec is for BERT models. The model directory holds the tokenizer as `tokenizer.json` (`params.tokenizer` names the file), and `params.max_positions` is the position limit of the model. The engine reads the file with the `tokenizers` package, which the `bert` extra installs (`uv pip install "tugatagger[bert]"`); without it, loading the model raises an error that names the extra. The model has two int64 inputs `input_ids` and `attention_mask`, each `[batch, n_pieces]`, and gives `logits` `[batch, n_pieces, n_labels]`. The engine cuts a sentence into chunks of whole words that fit in `max_positions` pieces with [CLS] and [SEP], runs one chunk at a time, and takes the logits of the first piece of each word. A word with no piece becomes [UNK]. Loading from a Hugging Face repo downloads `tokenizer.json` with the model.

### Hashing

Each slot is the string `<name>=<value>`. Its id is the CRC-32 of the UTF-8 bytes, modulo `dim`. CRC-32 gives the same id in every process. The Python `hash()` function does not, because Python randomises it for each process.

```python
from tugatagger.features import window_v1

print(window_v1(["Lisboa", "é", "bonita", "."], dim=1000).shape)
```

```text
(4, 20)
```

### Speed

The table gives the featurization speed on the test split of UD Portuguese-Bosque, 1,167 sentences and 27,604 tokens, on one CPU core of one laptop. The speed changes with the machine, so use the numbers to compare the specs only.

- A cold run starts in a new process with an empty cache. For `morph-v1`, the cold run includes the import of `tugamorph` and the start of its analyzer, approximately 0.06 s.
- `morph-v1` keeps the analysis of each word form in a cache. A warm run is a second pass over the same sentences, so it analyses no word form again.

| Spec | Cold run, tokens/s | Warm run, tokens/s |
| :--- | ---: | ---: |
| `window-v1` | 107,000–137,000 | 140,000–145,000 |
| `morph-v1` | 15,000–16,000 | 98,000–101,000 |

---
[← Spans](spans.md) · [Home](index.md) · [Advanced →](advanced.md)
