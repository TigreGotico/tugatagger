# Spans and the rules engine

`TugaTagger.analyze(text)` splits a text into tokens and returns one `Span` for each token. A `Span` keeps the position of the token in the input, so you can mark the text again without a search.

```python
from tugatagger import TugaTagger

tagger = TugaTagger(engine="rules")
for span in tagger.analyze("Eu falo muito e ele dá-lo."):
    print(span)
```

Output with the `lexicon` and `tugamorph` extras installed:

```
Span(text='Eu', start=0, end=2, upos='PRON', lemma=None, features={}, source='closed')
Span(text='falo', start=3, end=7, upos='VERB', lemma=None, features={'rule': 'subject_pronoun_verb'}, source='context')
Span(text='muito', start=8, end=13, upos='ADV', lemma=None, features={}, source='closed')
Span(text='e', start=14, end=15, upos='CCONJ', lemma=None, features={}, source='closed')
Span(text='ele', start=16, end=19, upos='PRON', lemma=None, features={}, source='closed')
Span(text='dá-lo', start=20, end=25, upos='VERB', lemma=None, features={'clitics': ['lo']}, source='morph')
Span(text='.', start=25, end=26, upos='PUNCT', lemma=None, features={}, source='closed')
```

Without the extras, `falo` is a `NOUN` from the default, and `dá-lo` is a `VERB` from the ending table (`source='suffix'`, no `lemma`):

```
Span(text='Eu', start=0, end=2, upos='PRON', lemma=None, features={}, source='closed')
Span(text='falo', start=3, end=7, upos='NOUN', lemma=None, features={}, source='default')
Span(text='muito', start=8, end=13, upos='ADV', lemma=None, features={}, source='closed')
Span(text='e', start=14, end=15, upos='CCONJ', lemma=None, features={}, source='closed')
Span(text='ele', start=16, end=19, upos='PRON', lemma=None, features={}, source='closed')
Span(text='dá-lo', start=20, end=25, upos='VERB', lemma=None, features={'clitics': ['lo']}, source='suffix')
Span(text='.', start=25, end=26, upos='PUNCT', lemma=None, features={}, source='closed')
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
| `feats` | The UD FEATS of the token as a dict of strings, such as `{"Mood": "Ind", "Tense": "Past", "VerbForm": "Fin", "Person": "3", "Number": "Sing"}`. `{}` when the engine reads none for this token, and `None` when tugamorph is not installed, because it is the only source. |

`features` can hold `tense_mood`, `person` and `number` (from tugamorph), `clitics` (a list of the pronoun forms in a hyphenated verb) and `rule` (the name of the context rule that set the tag).

## UD features

With tugamorph installed, a verb, an auxiliary or a participle gets `feats` from the tugamorph analysis (`tense_mood`, `person`, `number`) through the table `tugatagger/tagsets/tugamorph_ud.json`. Each row of the table cites its UD feature page. A participle gets VerbForm=Part, and Gender and Number from the form (`cantadas` is Fem and Plur). A token that is not verbal gets `{}`: tugamorph reads no gender or number of a noun. It also reads no imperative, so Mood=Imp is never produced. [Benchmarks](benchmarks.md) scores `feats` on every treebank whose gold has features.

```python
TugaTagger(engine="rules").analyze("Ele comeu.")[1].feats
# {'Mood': 'Ind', 'Tense': 'Past', 'VerbForm': 'Fin', 'Person': '3', 'Number': 'Sing'}
```

## Tag convention

The tags follow the UD Portuguese PUD treebank (`pt_pud`), the test set of the accuracy figures below. In that treebank possessives (`meu`, `nosso`) are `PRON` and modal verbs (`pode`, `deve`) are `AUX`. The Bosque treebank tags possessives `DET` and modals `VERB`, so scores on Bosque differ for these words.

## Tokens

- A token is a number (`3,50`), a word, or one other character. Punctuation is always a separate span. Whitespace never appears in a span.
- A hyphen or an apostrophe between letters keeps the parts in one token: `guarda-chuva`, `d'Ouro`.
- A verb with a clitic pronoun is one `VERB` span with the pronoun in `features["clitics"]`: `dá-lo`, `deu-me`, `fá-lo-ia`. The treebank convention splits these into separate words. A span follows the written word, so the offsets stay a plain slice of the input. A clitic with a leading hyphen after a space (`dá -lo`) is its own `PRON` span.
- A contraction of a preposition with an article, pronoun or demonstrative (`do`, `na`, `pelo`, `ao`, `à`, `dele`, `nisso`) is one `ADP` span. The treebank convention splits these into `ADP` and `DET` (or `PRON`). A span covers the written word, so it gets the tag of the first part.

## Evidence order

The `rules` engine tries these sources in order and keeps the first reading that applies. Each span records the one that won in `source`.

1. `closed`: the table of function words, contractions, numbers and punctuation.
2. `lexicon`: the ambiguous-word table `tugatagger/data/ambiguous_pos.json`, which ships with the package. The first listed reading wins until a context rule changes it.
3. `morph`: the tugamorph verbal analysis, when tugamorph is installed. A present or subjunctive reading in the second person is ignored, because it matches plural nouns such as `pessoas`.
4. `context`: a capitalised word in the middle of a sentence is `PROPN`.
5. `suffix`: the tugamorph suffix category, then a table of endings.
6. `default`: `NOUN`.

Context rules then revise a tag from the tags next to it. Each rule has a name, stored in `features["rule"]`.

| Rule | Effect |
| :--- | :--- |
| `subject_pronoun_verb` | After `eu`, `tu`, `ele`, `você`, `nós` and the like (adverbs and clitic pronouns may stand between), a word that can be a verb is `VERB`: `Eu falo`, `Ele fala`, `Você fala`, `Eu jogo à bola`. A word is a verb candidate when the ambiguous-word table lists a verb reading, or when tugamorph reads a present-tense stem of it as a verb (needs tugamorph). `como` is never changed, because the treebank tags it `SCONJ` or `ADP` after a pronoun. Not applied when the next word is already a verb. |
| `determiner_noun` | After a determiner or a preposition, a word that can be a noun is `NOUN`: `o pelo do gato` (`pelo` is in the ambiguous-word table). |
| `noun_after_determiner` | A verb reading from tugamorph right after a determiner is `NOUN`: `o poder`, `A mulher`. The verb features and the lemma are dropped. Inside a sentence, an infinitive after `a` is left to `a_before_infinitive`. Needs tugamorph. |
| `a_before_infinitive` | `a` before an infinitive is `ADP`: `começou a chorar`. Needs tugamorph. |
| `relative_que` | `que` after a noun or a preposition is `PRON`. On pt_pud it is right 102 times in 212 without extras and beats leaving `que` as `SCONJ` (84 times right) in both setups. |

## The engine in `tag()`

`TugaTagger(engine="rules").tag(text)` returns `[(span.text, span.upos), ...]`. The other engines do not change. `auto` uses the rules engine when no trained backend is loaded.

`analyze()` always runs the rules engine, whatever the `engine` of the instance. It reads the ambiguous-word table on every call, and it does not need tugalex.

## Accuracy

`examples/07_pud_accuracy.py` tags the gold tokens of a UD file joined by spaces and skips a sentence when the engine returns another token count. On the UD Portuguese PUD test file (22,070 tokens in the 953 sentences that align):

| Setup | UPOS |
| :--- | :--- |
| `rules`, tugamorph installed | 0.8175 |
| `rules`, tugamorph not installed | 0.7983 |

The ambiguous-word table has 27 words, so it adds little. tugamorph adds most of the gain; tugalex changes no tag. For comparison, `dummy` scores 0.7266, `lexicon` 0.6954 and `brill` 0.855 on their own aligned sets.

---
[← API reference](api.md) · [Home](../README.md)
