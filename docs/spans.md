# Spans and the rules engine

`TugaTagger.analyze(text)` splits a text into tokens and returns one `Span` for each token. A `Span` keeps the position of the token in the input, so you can mark the text again without a search.

```python
from tugatagger import TugaTagger

tagger = TugaTagger(engine="rules")
for span in tagger.analyze("Eu como pão e ele dá-lo."):
    print(span)
```

```
Span(text='Eu', start=0, end=2, upos='PRON', lemma=None, features={}, source='closed')
Span(text='como', start=3, end=7, upos='VERB', lemma=None, features={'rule': 'subject_pronoun_verb'}, source='context')
Span(text='pão', start=8, end=11, upos='NOUN', lemma=None, features={}, source='default')
Span(text='e', start=12, end=13, upos='CCONJ', lemma=None, features={}, source='closed')
Span(text='ele', start=14, end=17, upos='PRON', lemma=None, features={}, source='closed')
Span(text='dá-lo', start=18, end=23, upos='VERB', lemma=None, features={'clitics': ['lo']}, source='morph')
Span(text='.', start=23, end=24, upos='PUNCT', lemma=None, features={}, source='closed')
```

## The `Span` fields

`Span` is a frozen dataclass.

| Field | Meaning |
| :--- | :--- |
| `text` | The token. `input[start:end] == text` for every span. |
| `start`, `end` | Character offsets in the input. |
| `upos` | The Universal POS tag. |
| `lemma` | The lemma when tugamorph gives one, else `None`. |
| `features` | A dict. See below. |
| `source` | The evidence that set `upos`. |

`features` can hold `tense_mood`, `person` and `number` (from tugamorph), `clitics` (a list of the pronoun forms in a hyphenated verb) and `rule` (the name of the context rule that set the tag).

## Tokens

- A token is a number (`3,50`), a word, or one other character. Punctuation is always a separate span. Whitespace never appears in a span.
- A hyphen or an apostrophe between letters keeps the parts in one token: `guarda-chuva`, `d'Ouro`.
- A verb with a clitic pronoun is one `VERB` span with the pronoun in `features["clitics"]`: `dá-lo`, `deu-me`, `fá-lo-ia`. UD splits these into separate words. A span follows the written word, so the offsets stay a plain slice of the input. A clitic with a leading hyphen after a space (`dá -lo`) is its own `PRON` span.
- A contraction of a preposition with an article, pronoun or demonstrative (`do`, `na`, `pelo`, `ao`, `à`, `dele`, `nisso`) is one `ADP` span. UD splits these into `ADP` and `DET` (or `PRON`). A span covers the written word, so it gets the tag of the first part.

## Evidence order

The `rules` engine tries these sources in order and keeps the first reading that applies. Each span records the one that won in `source`.

1. `closed`: the table of function words, contractions, numbers and punctuation.
2. `lexicon`: the tugalex homograph table, when tugalex is installed. The first listed reading wins until a context rule changes it.
3. `morph`: the tugamorph verbal analysis, when tugamorph is installed. A present or subjunctive reading in the second person is ignored, because it matches plural nouns such as `pessoas`.
4. `context`: a capitalised word in the middle of a sentence is `PROPN`.
5. `suffix`: the tugamorph suffix category, then a table of endings.
6. `default`: `NOUN`.

Context rules then revise a tag from the tags next to it. Each rule has a name, stored in `features["rule"]`.

| Rule | Effect |
| :--- | :--- |
| `subject_pronoun_verb` | After `eu`, `tu`, `ele`, `nós` and the like (adverbs and clitic pronouns may stand between), a word that can be a verb is `VERB`: `Eu como pão`, `Eu jogo à bola`. Not applied when the next word is already a verb: `Eu como disse`. |
| `determiner_noun` | After a determiner or a preposition, a word that can be a noun is `NOUN`: `o pelo do gato`. |
| `noun_after_determiner` | A verb reading from tugamorph right after a determiner is `NOUN`: `o poder`. |
| `a_before_infinitive` | `a` before an infinitive is `ADP`. |
| `relative_que` | `que` after a noun or a preposition is `PRON`. |

## The engine in `tag()`

`TugaTagger(engine="rules").tag(text)` returns `[(span.text, span.upos), ...]`. The other engines and the `auto` order do not change.

`analyze()` always runs the rules engine, whatever the `engine` of the instance. It reads tugalex when the instance loaded the lexicon (engines `rules`, `lexicon` and `auto`, or a call to `load_lexicon()`).

## Accuracy

`examples/07_pud_accuracy.py` tags the gold tokens of a UD file joined by spaces and skips a sentence when the engine returns another token count. On the UD Portuguese PUD test file (22,070 tokens in the 953 sentences that align):

| Setup | UPOS |
| :--- | :--- |
| `rules`, tugalex and tugamorph installed | 0.8138 |
| `rules`, neither installed | 0.7956 |

tugalex has few homographs, so it adds little. tugamorph adds most of the gain. For comparison, `dummy` scores 0.7266, `lexicon` 0.6954 and `brill` 0.855 on their own aligned sets.

---
[← API reference](api.md) · [Home](../README.md)
