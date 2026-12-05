import re
from typing import List, Optional, Tuple

from tugatagger import _data
from tugatagger._data import (_CLOSED, _ENCLITICS, HAS_TUGAMORPH, _SUFFIX_CAT_TO_POS,
                              _SUFFIX_RULES, _TENSE_MOOD_TO_POS, _get_morph)
from tugatagger.rules import analyze_text
from tugatagger.span import ADDRESS, NUMBER, Span, tokenize

_NUMBER = re.compile(NUMBER)
_ADDRESS = re.compile(ADDRESS)
_JOINERS = re.compile(r"[-'’.]")
# Endings of the future and the conditional, which take a mesoclitic pronoun.
_MESOCLITIC_ENDINGS = frozenset({"á", "ás", "ão", "ei", "ia", "ias"})

__all__ = ["Span", "TugaTagger", "get_verb_tense"]


class TugaTagger:
    """
    A unified interface for Portuguese Part-of-Speech (POS) tagging.

    Supports multiple backends: spaCy, Stanza, Brill-style, and lexicon taggers.
    The 'auto' mode provides a fallback mechanism to ensure tagging works
    even if specific dependencies are missing.
    """

    def __init__(self, engine: str = "auto", spacy_model: str = "pt_core_news_lg",
                 stanza_lang: str = "pt"):
        """
        Create a TugaTagger configured for the chosen tagging engine and optionally preload backend models.

        Parameters:
            engine (str): Tagging engine to use: "spacy", "stanza", "brill", "lexicon", "rules", "dummy", or "auto".
                - "spacy": preload the spaCy model in strict mode.
                - "stanza": preload the Stanza neural pipeline in strict mode.
                - "brill": preload the Brill tagger in strict mode.
                - "lexicon": preload the tugalex lexicon in strict mode.
                - "rules": load tugalex when installed (not strict); tugamorph is used when installed.
                - "auto": attempt to preload spaCy and Brill (not strict).
            spacy_model (str): Name of the spaCy Portuguese model to load when using spaCy (default "pt_core_news_lg").
            stanza_lang (str): Language code for the Stanza pipeline (default "pt").

        Notes:
            Load failures for a backend will be propagated when that backend is loaded in strict mode.
            Stanza is a heavy, high-accuracy neural backend; it is only preloaded for engine="stanza"
            (not in "auto") to avoid an unexpected model download.
        """
        self.engine = engine
        self._spacy = self._brill = self._lexicon = self._stanza = None
        self._stanza_lang = stanza_lang

        if engine in ["spacy", "auto"]:
            self.load_spacy(spacy_model, strict=(engine == "spacy"))
        if engine in ["brill", "auto"]:
            self.load_brill(strict=(engine == "brill"))
        if engine in ["lexicon", "rules"]:
            self.load_lexicon(strict=(engine == "lexicon"))
        if engine == "stanza":
            self.load_stanza(stanza_lang, strict=True)

    def load_lexicon(self, strict: bool = True):
        try:
            from tugalex import TugaLexicon
            self._lexicon = TugaLexicon()
        except ImportError:
            if strict:
                raise

    def tag_stanza(self, sentence: str) -> List[Tuple[str, str]]:
        """
        Tag a sentence using the Stanza Portuguese neural pipeline.

        If the Stanza pipeline is not yet loaded, it will be initialized automatically.

        Returns:
            List[Tuple[str, str]]: A list of (token_text, UPOS) tuples, one per token,
            where the tag is Stanza's universal part-of-speech label.
        """
        if self._stanza is None:
            self.load_stanza(self._stanza_lang, strict=True)
        doc = self._stanza(sentence)
        return [(word.text, word.upos) for sent in doc.sentences for word in sent.words]

    def load_spacy(self, spacy_model: str = "pt_core_news_lg", strict: bool = True):
        """
        Load and cache a spaCy Portuguese NLP model on the instance.

        Parameters:
            spacy_model (str): Name of the spaCy model to load (e.g., "pt_core_news_lg").
            strict (bool): If True, re-raise any exception encountered while loading; if False, suppress the exception and leave `self._spacy` as None.

        Side effects:
            Assigns the loaded spaCy model to `self._spacy`.
        """
        try:
            import spacy
            self._spacy = spacy.load(spacy_model, disable=["ner", "parser"])
        except (ImportError, OSError):
            if strict:
                raise

    def load_stanza(self, lang: str = "pt", strict: bool = True):
        """
        Load and cache a Stanza Portuguese neural pipeline (tokenize + POS).

        Stanza is a high-accuracy neural tagger. Install with
        ``pip install tugatagger[stanza]``; the Portuguese models are downloaded
        automatically on first use (a few hundred MB).

        Parameters:
            lang (str): Stanza language code (default "pt").
            strict (bool): If True, re-raise any exception encountered while loading;
                if False, suppress it and leave `self._stanza` as None.

        Side effects:
            Assigns the loaded Stanza pipeline to `self._stanza`.
        """
        try:
            import stanza
            self._stanza = stanza.Pipeline(
                lang, processors="tokenize,pos", verbose=False
            )
        except (ImportError, OSError):
            if strict:
                raise

    def load_brill(self, strict: bool = True):
        """
        Load and cache a Brill-style Portuguese POS tagger on the instance.

        Parameters:
            strict (bool): If True, re-raise any exception encountered while importing or loading the tagger;
                if False, suppress load errors and leave `self._brill` unset when loading fails.
        """
        try:
            from brill_postaggers import BrillPostagger
            self._brill = BrillPostagger.from_pretrained("pt")
        except (ImportError, OSError):
            if strict:
                raise

    def tag(self, sentence: str) -> List[Tuple[str, str]]:
        """
        Tags a sentence using the configured engine.

        Args:
            sentence (str): The Portuguese text to tag.

        Returns:
            List[Tuple[str, str]]: A list of (word, tag) tuples.
        """
        engines = {
            "auto": self.tag_auto,
            "dummy": self.tag_dummy,
            "brill": self.tag_brill,
            "spacy": self.tag_spacy,
            "stanza": self.tag_stanza,
            "lexicon": self.tag_lexicon,
            "rules": self.tag_rules,
        }
        handler = engines.get(self.engine)
        if not handler:
            raise ValueError(f"Invalid engine: '{self.engine}'")
        return handler(sentence)

    def analyze(self, text: str) -> List[Span]:
        """
        Split `text` into tokens and tag each one with the rule-based engine.

        Each `Span` has the offsets of its token (`text[span.start:span.end] == span.text`),
        its UPOS, an optional lemma and features, and `source`, the evidence that set the tag.
        The ambiguous-word table always applies; tugamorph is used when installed.
        """
        return analyze_text(text)

    def tag_rules(self, sentence: str) -> List[Tuple[str, str]]:
        """Tag a sentence with the rule-based engine; one (token, UPOS) pair per span."""
        return [(span.text, span.upos) for span in self.analyze(sentence)]

    def tag_auto(self, sentence: str) -> List[Tuple[str, str]]:
        """
        Tag a sentence with the first loaded trained backend, in the order Brill, spaCy.

        Falls back to the rules engine when neither loaded.
        """
        if self._brill is not None:
            return self.tag_brill(sentence)
        if self._spacy is not None:
            return self.tag_spacy(sentence)
        return self.tag_rules(sentence)

    def tag_brill(self, sentence: str) -> List[Tuple[str, str]]:
        """
        Tag a sentence using the Brill-style POS tagger.

        If the Brill tagger is not yet loaded, it will be initialized automatically.

        Parameters:
            sentence (str): Raw text sentence to be tagged.

        Returns:
            List[Tuple[str, str]]: List of (token, POS-tag) pairs for the input sentence.
        """
        if self._brill is None:
            self.load_brill(strict=True)
        return self._brill.tag(sentence)

    def tag_spacy(self, sentence: str) -> List[Tuple[str, str]]:
        """
        Tag a sentence using the configured spaCy Portuguese model.

        Returns:
            List[Tuple[str, str]]: A list of (token_text, POS_tag) tuples, one per token. `POS_tag` is spaCy's coarse-grained part-of-speech label.
        """
        if self._spacy is None:
            self.load_spacy(strict=True)
        doc = self._spacy(sentence)
        return [(tok.text, tok.pos_) for tok in doc]

    def tag_lexicon(self, sentence: str) -> List[Tuple[str, str]]:
        """Tag each token with the first tugalex tag of the word; unknown words use the heuristic."""
        if self._lexicon is None:
            self.load_lexicon(strict=True)
        tagged = []

        # TODO: improve this
        tokenize = lambda k: k.lower().replace(".", " .").replace("!", " !").replace("?", " ?").split()

        for word in tokenize(sentence):
            if word in _data.AMBIGUOUS_POS:
                # TODO: how to choose postag? use surrounding context
                tagged.append((word, _data.AMBIGUOUS_POS[word][0]))
            else:
                tagged.append((word, self._guess_pos(word)))
        return tagged

    @classmethod
    def tag_dummy(cls, sentence: str) -> List[Tuple[str, str]]:
        """
        Split the sentence with the rules tokenizer and tag each token with the heuristic.

        Closed-class words, digits and punctuation come from tables. Other words use
        tugamorph when installed, then a suffix table, then NOUN or PROPN.
        """
        return [(m.group(), cls._guess_pos(m.group())) for m in tokenize(sentence)]

    @staticmethod
    def _guess_pos(word: str) -> str:
        """Heuristic POS guess for a single word.

        Uses tugamorph morphological analysis when available for better coverage of
        verbal forms and derivational suffixes.  Falls back to a compact rule table
        when tugamorph is not installed.
        """
        lower_word = word.lower()

        if _NUMBER.fullmatch(word):
            return "NUM"
        if _ADDRESS.fullmatch(word):
            return "SYM"
        if not _JOINERS.sub("", word).isalnum():
            return "PUNCT"

        if lower_word in _CLOSED:
            return _CLOSED[lower_word]

        # Mesoclisis: "far-se-á" is the verb "fará" with "se", one VERB token in UD.
        parts = lower_word.split("-")
        if len(parts) == 3 and parts[1] in _ENCLITICS and parts[2] in _MESOCLITIC_ENDINGS:
            return "VERB"
        # UD splits "dá-lo" into VERB + PRON; one token takes the tag of its first word.
        head, _, tail = lower_word.rpartition("-")
        if tail in _ENCLITICS:
            return "VERB" if head else "PRON"
        # Morphology and suffixes read only one part of a compound: NOUN in most UD gold rows.
        if head:
            return "PROPN" if word[0].isupper() else "NOUN"

        if HAS_TUGAMORPH:
            result = _get_morph().analyze(lower_word)
            if result.verbal is not None:
                tm = result.verbal.tense_mood or ""
                if tm == "participle":
                    return "ADJ"
                return _TENSE_MOOD_TO_POS.get(tm, "VERB")
            if result.suffix is not None:
                pos = _SUFFIX_CAT_TO_POS.get(result.suffix[1])
                if pos:
                    return pos

        for suffix, tag in _SUFFIX_RULES:
            if lower_word.endswith(suffix) and len(lower_word) > len(suffix):
                return tag

        # Capitalised word not at start → likely proper noun
        if word[0].isupper() and len(word) > 1 and word[1:].islower():
            return "PROPN"

        return "NOUN"


def get_verb_tense(word: str) -> Optional[dict]:
    """Return structured verbal morphology for *word*, or None if not a verb.

    Requires tugamorph to be installed.  When it is, returns a dict with the keys:

        tense_mood      str   — e.g. "pres_ind", "pret_perf", "subj_imperf", "gerund",
                                     "participle", "conditional", "fut_ind" …
        person          int|None  — 1, 2, or 3
        number          str|None  — "sg" or "pl"
        conjugation     int|None  — 1 (-ar), 2 (-er), 3 (-ir)
        is_past_participle bool
        lemma           str|None  — infinitive guess, e.g. "cantar"
        is_irregular    bool

    Returns None when:
        - tugamorph is not installed
        - the word is not recognised as a verbal form

    Example::

        >>> get_verb_tense("cantavam")
        {'tense_mood': 'imperf', 'person': 3, 'number': 'pl', 'conjugation': 1,
         'is_past_participle': False, 'lemma': 'cantar', 'is_irregular': False}

        >>> get_verb_tense("disseram")
        {'tense_mood': 'pret_perf', 'person': 3, 'number': 'pl', 'conjugation': None,
         'is_past_participle': False, 'lemma': 'dizer', 'is_irregular': True}
    """
    if not HAS_TUGAMORPH:
        return None
    result = _get_morph().analyze(word.lower())
    v = result.verbal
    if v is None:
        return None
    return {
        "tense_mood": v.tense_mood,
        "person": v.person,
        "number": v.number,
        "conjugation": v.conjugation_class,
        "is_past_participle": v.is_past_participle,
        "lemma": result.lemma_guess,
        "is_irregular": v.is_irregular,
    }


if __name__ == "__main__":
    # Initialize with 'auto' to use the best available engine
    tagger = TugaTagger(engine="auto")

    text = "O gato preto pulou o muro."

    print(f"Using engine: {tagger.engine}")
    tags = tagger.tag(text)

    for word, pos in tags:
        print(f"{word:10} -> {pos}")