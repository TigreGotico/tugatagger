# Spans and the rules engine
<!-- agent-hint
covers: analyze(), the fields of a Span, the tokenizer, the evidence order and the context rules of the rules engine
source: tugatagger/rules.py:analyze_text, tugatagger/rules.py:CONTEXT_RULES, tugatagger/span.py:Span
generated: no
verify: .venv/bin/python -m pytest -q tests/test_docs.py -k spans
see: advanced.md
-->

`TugaTagger.analyze(text)` splits a text into tokens and returns one `Span` for each token. A `Span` keeps the position of its token in the input, so you can mark the text again without a search.

```python
from tugatagger import TugaTagger

for span in TugaTagger(engine="rules").analyze("Eu falo muito e ele dá-lo."):
    print(span)
```

With the `tugamorph` extra installed, the output is:

```text
Span(text='Eu', start=0, end=2, upos='PRON', lemma=None, features={}, source='closed', feats={})
Span(text='falo', start=3, end=7, upos='VERB', lemma=None, features={'rule': 'subject_pronoun_verb'}, source='context', feats={})
Span(text='muito', start=8, end=13, upos='ADV', lemma=None, features={}, source='closed', feats={})
Span(text='e', start=14, end=15, upos='CCONJ', lemma=None, features={}, source='closed', feats={})
Span(text='ele', start=16, end=19, upos='PRON', lemma=None, features={}, source='closed', feats={})
Span(text='dá-lo', start=20, end=25, upos='VERB', lemma=None, features={'clitics': ['lo']}, source='morph', feats={})
Span(text='.', start=25, end=26, upos='PUNCT', lemma=None, features={}, source='closed', feats={})
```

Without `tugamorph`, the same call gives `falo` as a `NOUN` from the default source, and `dá-lo` as a `VERB` from the ending table. The `feats` field is `None`, because tugamorph is the only source of features. Block the package to get this output:

```python
import sys

sys.modules["tugamorph"] = None
sys.modules["tugalex"] = None

from tugatagger import TugaTagger

for span in TugaTagger(engine="rules").analyze("Eu falo muito e ele dá-lo."):
    print(span)
```

```text
Span(text='Eu', start=0, end=2, upos='PRON', lemma=None, features={}, source='closed', feats=None)
Span(text='falo', start=3, end=7, upos='NOUN', lemma=None, features={}, source='default', feats=None)
Span(text='muito', start=8, end=13, upos='ADV', lemma=None, features={}, source='closed', feats=None)
Span(text='e', start=14, end=15, upos='CCONJ', lemma=None, features={}, source='closed', feats=None)
Span(text='ele', start=16, end=19, upos='PRON', lemma=None, features={}, source='closed', feats=None)
Span(text='dá-lo', start=20, end=25, upos='VERB', lemma=None, features={'clitics': ['lo']}, source='suffix', feats=None)
Span(text='.', start=25, end=26, upos='PUNCT', lemma=None, features={}, source='closed', feats=None)
```

## The `Span` fields

`Span` is a frozen dataclass.

| Field | Meaning |
| :--- | :--- |
| `text` | The token. `input[start:end] == text` for every span. |
| `start`, `end` | Character offsets in the input. |
| `upos` | The Universal POS tag. |
| `lemma` | The lemma, or `None`. tugamorph fills it: `lemma_guess` in `tugatagger/rules.py` reads the tugamorph analysis. |
| `features` | A dict with the evidence keys, described below. |
| `source` | The evidence that set `upos`. See [Evidence order](#evidence-order). |
| `feats` | The UD FEATS of the token as a dict of strings. `{}` when tugamorph is installed and the token has none. `None` when tugamorph is not installed. |

`features` can hold `tense_mood`, `person` and `number` (from tugamorph), `clitics` (the pronoun forms in a hyphenated verb) and `rule` (the name of the context rule that set the tag).

The lemma of a verb comes from the same analysis:

```python
from tugatagger import TugaTagger

print(TugaTagger(engine="rules").analyze("Ele comeu.")[1].lemma)
```

```text
comer
```

## UD features

With tugamorph installed, a verb, an auxiliary or a participle gets `feats` from the tugamorph analysis, through the table `tugatagger/tagsets/tugamorph_ud.json`. Each row of the table cites its UD feature page. A participle gets `VerbForm=Part`, with Gender and Number from its form. A token that is not verbal gets `{}`, because tugamorph reads no gender or number of a noun. tugamorph reads no imperative, so `Mood=Imp` is never produced.

```python
from tugatagger import TugaTagger

print(TugaTagger(engine="rules").analyze("Ele comeu.")[1].feats)
```

```text
{'Mood': 'Ind', 'Tense': 'Past', 'VerbForm': 'Fin', 'Person': '3', 'Number': 'Sing'}
```

## Tag convention

The tags follow the UD Portuguese PUD treebank (`pt_pud`). In that treebank, possessives (`meu`, `nosso`) are `PRON`, and modal verbs (`pode`, `deve`) are `AUX`. The Bosque treebank tags possessives as `DET` and modal verbs as `VERB`, so scores on Bosque differ for these words. [Benchmarks](benchmarks.md) gives the scores per treebank.

## Tokens

- A token is a number (`3,50`), a word, or one other character. Punctuation is always a separate span. A span never contains whitespace.
- A hyphen or an apostrophe between letters keeps the parts in one token: `guarda-chuva`, `d'Ouro`.
- A verb with a clitic pronoun is one `VERB` span, and the pronoun is in `features["clitics"]`: `dá-lo`, `deu-me`, `fá-lo-ia`. The treebank convention splits these into separate words. A span follows the written word, so its offsets are a plain slice of the input.
- A contraction of a preposition with an article, pronoun or demonstrative (`do`, `na`, `pelo`, `ao`, `à`, `dele`, `nisso`) is one `ADP` span. The treebank convention splits these into `ADP` and `DET` or `PRON`. The span gets the tag of the first part.

## Evidence order

The `rules` engine tries these sources in order, and keeps the first reading that applies. Each span records the source that won in `source`.

1. `closed`: the table of function words, contractions, numbers and punctuation.
2. `lexicon`: the ambiguous-word table `tugatagger/data/ambiguous_pos.json`. The first listed reading wins until a context rule changes it.
3. `morph`: the tugamorph verbal analysis, when tugamorph is installed.
4. `context`: a capitalised word in the middle of a sentence is `PROPN`.
5. `suffix`: the tugamorph suffix category, then the table of endings.
6. `default`: `NOUN`.

Context rules then revise a tag from the tags next to it. Each rule has a name, which is stored in `features["rule"]`.

| Rule | Effect |
| :--- | :--- |
| `subject_pronoun_verb` | After `eu`, `tu`, `ele`, `você`, `nós` and similar words, a word that can be a verb is `VERB`. Adverbs and clitic pronouns may stand between them: `Eu falo`, `Ele fala`, `Você fala`. It does not apply when the next word is already a verb. |
| `determiner_noun` | After a determiner or a preposition, a word that can be a noun is `NOUN`: `o pelo do gato`. |
| `noun_after_determiner` | A verb reading from tugamorph right after a determiner is `NOUN`: `o poder`. The verb features and the lemma are removed. |
| `a_before_infinitive` | `a` before an infinitive is `ADP`: `começou a chorar`. |
| `relative_que` | `que` after a noun or a preposition is `PRON`. |
| `bare_first_person` | A noun homograph in `-o` is a first person verb after a time adverb, `não`, `quando`, `Se` at the sentence start, or an adverbial phrase at the clause start: `Quando acordo, tomo café`. |

## The engine in `tag()`

`TugaTagger(engine="rules").tag(text)` returns `[(span.text, span.upos), ...]`. The other engines do not change. `auto` uses the rules engine when no ONNX model is loaded and the `brill` extra is not installed.

`analyze()` always runs the rules engine, whatever the `engine` of the instance. It reads the ambiguous-word table on every call, and it does not need tugalex.

## Accuracy

The UPOS accuracy of the rules engine, with and without the extras, is in the [Benchmarks](benchmarks.md) page.

---
[← API reference](api.md) · [Home](index.md) · [ONNX models →](onnx.md)
