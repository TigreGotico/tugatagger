"""Rule-based span analysis.

Evidence order for one token: closed-class table, ambiguous-word readings,
tugamorph verbal analysis, mid-sentence capital, suffix guess, NOUN. Context
rules then revise homographs from the neighbouring tags.
"""
import re
from dataclasses import replace
from typing import Dict, FrozenSet, List, Optional

from tugatagger import _data
from tugatagger._data import (_CLOSED, _CLOSED_VERB_ALT, _CONTRACTIONS, _ENCLITICS,
                              _RULES_EXTRA, _SUBJECT_PRONOUNS, _SUFFIX_CAT_TO_POS, _SUFFIX_RULES,
                              _TENSE_MOOD_TO_POS)
from tugatagger.span import ADDRESS, CURRENCY, SOCIAL, Span, tokenize
from tugatagger.tagsets import verb_feats

_ADDRESS = re.compile(ADDRESS)
_SOCIAL = re.compile(SOCIAL)
_SYMBOL = re.compile(CURRENCY + r"|(?:[:;=]-?[()DPp]|,\)|=>)")
_HOUR = re.compile(r"\d+h(?:\d+)?(?:min)?")
_CONJUNCTIONS = ("e", "ou")
_RULES_CLOSED = {**_CLOSED, **_RULES_EXTRA}
_SENTENCE_END = frozenset(".!?")
# tugamorph reads a plural noun as a 2nd person present verb ("pessoas").
_AMBIGUOUS_TENSES = frozenset({"pres_ind", "subj_pres"})
_VERBAL_KEYS = frozenset({"tense_mood", "person", "number", "clitics"})
_PRESENT_ENDINGS = ("amos", "emos", "imos", "ais", "eis", "as", "es", "am", "em", "is", "o", "a", "e")
_CLITIC_PRONOUNS = frozenset({"me", "te", "se", "lhe", "lhes", "nos", "vos"})
_VERBAL_CUES = frozenset("não quando só nunca sempre hoje agora ontem amanhã".split())
_PAST_ADVERBS = frozenset(("ontem", "anteontem"))
_INFINITIVE_AUX = frozenset(("ser", "estar", "ter", "haver"))
_NON_FINITE = frozenset(("none", "infinitive", "gerund", "participle"))
_DEMONSTRATIVES = frozenset(
    "este esta estes estas esse essa esses essas aquele aquela aqueles aquelas".split())


def _closed(word: str, lower: str) -> Optional[Span]:
    if lower in _CONTRACTIONS:
        return Span(word, 0, 0, "ADP", source="closed")
    if lower.startswith("-") and lower[1:] in _ENCLITICS:
        return Span(word, 0, 0, "PRON", source="closed")
    if lower in _RULES_CLOSED:
        return Span(word, 0, 0, _RULES_CLOSED[lower], source="closed")
    return None


def _lexicon(word: str, lower: str) -> Optional[Span]:
    readings = _data.AMBIGUOUS_POS.get(lower)
    if readings is None:
        return None
    return Span(word, 0, 0, readings[0], source="lexicon")


def _verbal_features(verbal) -> Dict[str, object]:
    fields = {"tense_mood": verbal.tense_mood, "person": verbal.person,
              "number": verbal.number}
    return {k: v for k, v in fields.items() if v is not None}


def _morph(word: str, lower: str) -> Optional[Span]:
    result = _data._get_morph().analyze(lower)
    if "-" in lower:
        if result.clitic is None:
            return None
        lemma = result.lemma_guess
        features = {"clitics": [result.clitic.form]}
        if result.verbal is not None:
            features.update(_verbal_features(result.verbal))
        return Span(word, 0, 0, "VERB", lemma, features, "morph")
    verbal = result.verbal
    if verbal is None:
        return None
    if verbal.tense_mood == "participle":
        return Span(word, 0, 0, "ADJ", result.lemma_guess,
                    _verbal_features(verbal), "morph")
    if verbal.tense_mood in _AMBIGUOUS_TENSES and verbal.person == 2:
        return None
    upos = _TENSE_MOOD_TO_POS.get(verbal.tense_mood or "", "VERB")
    return Span(word, 0, 0, upos, result.lemma_guess,
                _verbal_features(verbal), "morph")


def _enclitic_suffix(word: str, lower: str) -> Optional[Span]:
    """Hyphenated verb with a clitic, when tugamorph is absent."""
    stem, _, clitic = lower.rpartition("-")
    if stem and clitic in _ENCLITICS and stem not in _RULES_CLOSED:
        return Span(word, 0, 0, "VERB", features={"clitics": [clitic]}, source="suffix")
    return None


def _suffix(word: str, lower: str) -> Optional[Span]:
    if _data.HAS_TUGAMORPH:
        suffix = _data._get_morph().analyze(lower).suffix
        if suffix is not None and suffix[1] in _SUFFIX_CAT_TO_POS:
            return Span(word, 0, 0, _SUFFIX_CAT_TO_POS[suffix[1]], source="suffix")
    for ending, upos in _SUFFIX_RULES:
        if lower.endswith(ending) and len(lower) > len(ending):
            return Span(word, 0, 0, upos, source="suffix")
    return None


def _mid_sentence_capital(word: str, initial: bool) -> bool:
    """A capitalised, non-initial word that is not all caps; the ambiguous-word table does not apply."""
    return word[0].isupper() and not initial and not word.isupper()


def _read(word: str, initial: bool) -> Span:
    lower = word.lower()
    if _SOCIAL.fullmatch(word):
        return Span(word, 0, 0, "PROPN", source="closed")
    if _SYMBOL.fullmatch(word):
        return Span(word, 0, 0, "SYM", source="closed")
    if _HOUR.fullmatch(word):
        return Span(word, 0, 0, "NOUN", source="closed")
    if "/" in word:
        parts = lower.split("/")
        if all(part in _CONJUNCTIONS for part in parts):
            return Span(word, 0, 0, "CCONJ", source="closed")
        if lower in ("c/", "p/"):
            return Span(word, 0, 0, "ADP", source="closed")
    if not word[0].isalnum() and not (len(word) > 1 and word[0] == "-" and word[1].isalpha()):
        return Span(word, 0, 0, "PUNCT", source="closed")
    if _ADDRESS.fullmatch(word):
        return Span(word, 0, 0, "SYM", source="closed")
    if word[0].isdigit():
        return Span(word, 0, 0, "NUM", source="closed")
    span = _closed(word, lower)
    if span is None and not _mid_sentence_capital(word, initial):
        span = _lexicon(word, lower)
    if span is None and _data.HAS_TUGAMORPH:
        span = _morph(word, lower)
    if span is None and "-" in lower and not _data.HAS_TUGAMORPH:
        span = _enclitic_suffix(word, lower)
    if span is None and word[0].isupper() and not initial and len(word) > 1:
        span = Span(word, 0, 0, "PROPN", source="context",
                    features={"rule": "capital_mid_sentence"})
    if span is None:
        span = _suffix(word, lower)
    if span is None:
        span = Span(word, 0, 0, "NOUN")
    return span


def _finite_verb_form(lower: str) -> bool:
    """True when a present-tense ending leaves a stem whose infinitive tugamorph reads as a verb."""
    for ending in _PRESENT_ENDINGS:
        if lower.endswith(ending) and len(lower) - len(ending) > 1:
            stem = lower[:-len(ending)]
            for infinitive in ("ar", "er", "ir"):
                if _data._get_morph().analyze(stem + infinitive).verbal is not None:
                    return True
    return False


def _alternatives(lower: str, span: Span, table: bool) -> FrozenSet[str]:
    """Other UPOS values the word can take."""
    alts = set(_data.AMBIGUOUS_POS.get(lower, ())) if table else set()
    if lower in _CLOSED_VERB_ALT:
        alts.add("VERB")
    elif span.source == "default" and _data.HAS_TUGAMORPH and _finite_verb_form(lower):
        alts.add("VERB")
    return frozenset(alts)


def _subject_pronoun_verb(spans: List[Span], alts: List[FrozenSet[str]], i: int) -> Optional[str]:
    """After a subject pronoun, a word that can be a verb is a verb: "Eu como pão"."""
    span = spans[i]
    if "VERB" not in alts[i] or span.upos == "VERB" or span.text.lower() in _CONTRACTIONS:
        return None
    if i + 1 < len(spans) and spans[i + 1].upos == "VERB":
        return None
    j = i - 1
    while j >= 0 and (spans[j].upos == "ADV" or spans[j].text.lower() in _CLITIC_PRONOUNS):
        j -= 1
    if j >= 0 and spans[j].text.lower() in _SUBJECT_PRONOUNS:
        return "VERB"
    return None


def _determiner_noun(spans: List[Span], alts: List[FrozenSet[str]], i: int) -> Optional[str]:
    """After a determiner or preposition, a word that can be a noun is a noun."""
    if "NOUN" in alts[i] and spans[i].upos != "NOUN" and i > 0 \
            and spans[i - 1].upos in ("DET", "ADP"):
        return "NOUN"
    return None


def _noun_after_determiner(spans: List[Span], alts: List[FrozenSet[str]], i: int) -> Optional[str]:
    """A verb reading from morphology or a suffix after a determiner is a noun: "o poder", "a mulher".

    Inside a sentence "a" before an infinitive is a preposition ("começou a chorar"),
    so that reading is left to `a_before_infinitive`. A demonstrative that the closed
    table tags PRON counts as a determiner before an infinitive-shaped word: "este mar".
    """
    span = spans[i]
    if span.upos != "VERB" or i == 0:
        return None
    previous = spans[i - 1]
    infinitive_shaped = span.features.get("tense_mood") == "infinitive" \
        or (span.source == "suffix" and span.text.lower().endswith(("ar", "er", "ir")))
    if previous.text.lower() in _DEMONSTRATIVES:
        return "NOUN" if infinitive_shaped else None
    if span.source not in ("morph", "suffix") or previous.upos != "DET":
        return None
    sentence_start = i == 1 or spans[i - 2].text in _SENTENCE_END
    if previous.text.lower() == "a" and infinitive_shaped and not sentence_start:
        return None
    return "NOUN"


def _a_before_infinitive(spans: List[Span], alts: List[FrozenSet[str]], i: int) -> Optional[str]:
    """"a" before an infinitive is a preposition: "a fazer"."""
    if spans[i].text.lower() == "a" and i + 1 < len(spans) \
            and spans[i + 1].features.get("tense_mood") in ("none", "infinitive"):
        return "ADP"
    return None


def _finite_verb_follows(spans: List[Span], alts: List[FrozenSet[str]], i: int) -> bool:
    """True when a finite verb follows spans[i] in its clause, with only "não", clitics,
    adjectives, one bare noun or "de" and a noun in between: "gosto não chega", "jogo limpo é raro".

    A finite verb is a closed-table or tugamorph verb that is not an infinitive. A noun
    that only has a verb reading in `alts` ("chega", "falta") counts after "não".
    Suffix guesses do not count, and a comma, conjunction or other word ends the search.
    """
    nouns_left = 1
    seen_de = False
    for j in range(i + 1, len(spans)):
        span, text = spans[j], spans[j].text.lower()
        if span.upos in ("VERB", "AUX") and span.source in ("closed", "morph") \
                and span.features.get("tense_mood") not in _NON_FINITE \
                and text not in _INFINITIVE_AUX:
            return True
        if span.upos == "NOUN" and "VERB" in alts[j] and text.endswith(("a", "e")) \
                and spans[j - 1].text.lower() == "não":
            return True
        if text == "não" or text in _CLITIC_PRONOUNS or span.upos == "ADJ":
            continue
        if text == "de" and not seen_de:
            seen_de, nouns_left = True, 1
        elif span.upos in ("NOUN", "PROPN") and nouns_left:
            nouns_left -= 1
        else:
            return False
    return False


def _bare_first_person(spans: List[Span], alts: List[FrozenSet[str]], i: int) -> Optional[str]:
    """A noun homograph in -o is a first person verb after a time adverb, "não", "quando",
    "Se" at the sentence start, an adverbial phrase at the clause start, or a clause
    that this rule made verbal: "Quando acordo, tomo café", "Hoje almoço", "À noite jogo xadrez".

    A sentence end after it keeps the noun reading, and so does a bare noun at the start
    of the sentence: "Jogo de xadrez às nove."
    """
    span = spans[i]
    if span.upos != "NOUN" or "VERB" not in alts[i] or not span.text.lower().endswith("o") \
            or i == 0 or i + 1 >= len(spans) or spans[i + 1].text in _SENTENCE_END:
        return None
    previous = spans[i - 1]
    cue = previous.text.lower()
    if cue in _PAST_ADVERBS:
        return None
    if cue in _VERBAL_CUES or previous.text == "Se":
        # "Quando" opens a subordinate clause: a finite verb after it is the main verb.
        if cue != "quando" and _finite_verb_follows(spans, alts, i):
            return None
        return "VERB"
    if previous.upos == "NOUN" and i >= 2 and spans[i - 2].upos == "ADP" \
            and (i == 2 or spans[i - 3].text in _SENTENCE_END):
        return None if _finite_verb_follows(spans, alts, i) else "VERB"
    if previous.text == ",":
        start = i - 1
        while start > 0 and spans[start - 1].text not in _SENTENCE_END:
            start -= 1
        if any(s.features.get("rule") == "bare_first_person" for s in spans[start:i - 1]):
            return "VERB"
    return None


def _relative_que(spans: List[Span], alts: List[FrozenSet[str]], i: int) -> Optional[str]:
    """"que" after a noun or a preposition is a relative pronoun: "a casa em que"."""
    if spans[i].text.lower() == "que" and i > 0 and spans[i - 1].upos in ("NOUN", "PROPN", "ADP"):
        return "PRON"
    return None


CONTEXT_RULES: List[tuple] = [
    ("noun_after_determiner", _noun_after_determiner),
    ("a_before_infinitive", _a_before_infinitive),
    ("relative_que", _relative_que),
    ("subject_pronoun_verb", _subject_pronoun_verb),
    ("determiner_noun", _determiner_noun),
    ("bare_first_person", _bare_first_person),
]


def _ud_feats(span: Span) -> Dict[str, str]:
    """UD FEATS of a verb, an auxiliary or a participle, from the tugamorph analysis."""
    reading = span.features
    if "tense_mood" not in reading:
        if span.upos not in ("VERB", "AUX"):
            return {}
        verbal = _data._get_morph().analyze(span.text.lower()).verbal
        if verbal is None:
            return {}
        return verb_feats(verbal.tense_mood, verbal.person, verbal.number)
    return verb_feats(reading["tense_mood"], reading.get("person"), reading.get("number"))


def analyze_text(text: str) -> List[Span]:
    """Tag `text` with the rules."""
    spans: List[Span] = []
    initials: List[bool] = []
    for m in tokenize(text):
        initial = not spans or spans[-1].text in _SENTENCE_END
        initials.append(initial)
        read = _read(m.group(), initial)
        spans.append(replace(read, start=m.start(), end=m.end()))
    alts = [_alternatives(s.text.lower(), s, not _mid_sentence_capital(s.text, initial))
            for s, initial in zip(spans, initials)]
    for name, rule in CONTEXT_RULES:
        for i in range(len(spans)):
            upos = rule(spans, alts, i)
            if upos is not None:
                old = spans[i]
                if upos == "NOUN":
                    features, lemma = {k: v for k, v in old.features.items() if k not in _VERBAL_KEYS}, None
                else:
                    features, lemma = old.features, old.lemma
                spans[i] = replace(old, upos=upos, source="context", lemma=lemma,
                                   features={**features, "rule": name})
    if _data.HAS_TUGAMORPH:
        spans = [replace(s, feats=_ud_feats(s)) for s in spans]
    return spans
