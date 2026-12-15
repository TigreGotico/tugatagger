import logging
import pickle
import re
from typing import List, Optional, Tuple

from tugatagger import _data
from tugatagger._data import (_CLOSED, _ENCLITICS, HAS_TUGAMORPH, _SUFFIX_CAT_TO_POS,
                              _SUFFIX_RULES, _TENSE_MOOD_TO_POS, _get_morph)
from tugatagger.rules import analyze_text
from tugatagger.span import ADDRESS, NUMBER, Span, tag_surface, tokenize

_NUMBER = re.compile(NUMBER)
_ADDRESS = re.compile(ADDRESS)
_JOINERS = re.compile(r"[-'’.]")
# Endings of the future and the conditional, which take a mesoclitic pronoun.
_MESOCLITIC_ENDINGS = frozenset({"á", "ás", "ão", "ei", "ia", "ias"})

__all__ = ["Span", "TugaTagger", "get_verb_tense"]

LOG = logging.getLogger("tugatagger")

# The models that `auto` tries in order, as (folder of TigreGotico/tugatagger-models, pinned commit of its main
# branch): two BERTimbau int8 models (104 MB, then 171 MB), a morph-v1 model (needs tugamorph), then a window-v1 model.
_MODELS_COMMIT = "a1f5c845e91182a577bad405d61fe810307c4055"
DEFAULT_MODELS: List[Tuple[str, str]] = [
    ("bertimbau-base-ud-equal-int8", _MODELS_COMMIT),
    ("bertimbau-base-ud-bosque-int8", _MODELS_COMMIT),
    ("linearsvc-morph-v1-clean", _MODELS_COMMIT),
    ("linearsvc-window-v1-clean-2e16-int16", _MODELS_COMMIT),
]


class TugaTagger:
    """
    A unified interface for Portuguese Part-of-Speech (POS) tagging.

    Supports multiple backends: spaCy, Stanza, Brill-style, and lexicon taggers.
    The 'auto' mode uses the first ONNX model that loads (BERTimbau, morph-v1, then window-v1), else the
    Brill tagger when the `brill` extra is installed, else the rules engine.
    """

    def __init__(self, engine: str = "auto", spacy_model: str = "pt_core_news_lg",
                 stanza_lang: str = "pt", model: Optional[str] = None,
                 revision: Optional[str] = None):
        """
        Create a TugaTagger configured for the chosen tagging engine and optionally preload backend models.

        Parameters:
            engine (str): Tagging engine to use: "onnx", "spacy", "stanza", "brill", "lexicon", "rules", "dummy", or "auto".
                - "onnx": load the ONNX model `model` (a local directory, a folder name of TigreGotico/tugatagger-models, or "<owner>/<repo>/<folder>") in strict mode.
                - "spacy": preload the spaCy model in strict mode.
                - "stanza": preload the Stanza neural pipeline in strict mode.
                - "brill": preload the Brill tagger in strict mode.
                - "lexicon": preload the tugalex lexicon in strict mode.
                - "rules": load tugalex when installed (not strict); tugamorph is used when installed.
                - "auto": load `model`, else the first of DEFAULT_MODELS that loads, as ONNX; else Brill; else "rules". See docs/onnx.md.
            spacy_model (str): Name of the spaCy Portuguese model to load when using spaCy (default "pt_core_news_lg").
            stanza_lang (str): Language code for the Stanza pipeline (default "pt").
            model (str): ONNX model: a local directory, a folder name of TigreGotico/tugatagger-models, or "<owner>/<repo>/<folder>".
            revision (str): Commit of the Hugging Face repo of `model`.

        Notes:
            Load failures for a backend will be propagated when that backend is loaded in strict mode.
            Stanza is a heavy, high-accuracy neural backend; it is only preloaded for engine="stanza"
            (not in "auto") to avoid an unexpected model download.
        """
        self.engine = engine
        self._spacy = self._brill = self._lexicon = self._stanza = self._onnx = None
        self._stanza_lang = stanza_lang

        if engine == "onnx":
            self.load_onnx(model, revision)
        if engine == "auto":
            self.load_onnx_or_rules([(model, revision)] if model else DEFAULT_MODELS, explicit=bool(model))
            if self._onnx is None:
                self.load_brill(strict=False)
        if engine == "spacy":
            self.load_spacy(spacy_model)
        if engine == "brill":
            self.load_brill()
        if engine in ["lexicon", "rules"]:
            self.load_lexicon(strict=(engine == "lexicon"))
        if engine == "stanza":
            self.load_stanza(stanza_lang, strict=True)

    def load_onnx(self, model: str, revision: Optional[str] = None):
        """Load an ONNX model into `self._onnx`; needs the `onnx` extra."""
        from tugatagger.onnx_engine import OnnxTagger
        self._onnx = OnnxTagger.load(model, revision)

    def load_onnx_or_rules(self, models: List[Tuple[str, Optional[str]]], explicit: bool = False):
        """Load the first of `models` that loads; with none, leave `auto` on its Brill and rules fallback.

        A missing optional package (`onnxruntime` or `tugamorph` for a morph-v1 model) is a debug
        message for a default model. Any other failure, and every failure of an `explicit` model,
        logs one warning for that model.
        """
        if not models:
            LOG.debug("No default ONNX model is set; the 'auto' engine falls back to Brill or the 'rules' engine.")
            return
        try:
            from tugatagger.onnx_engine import LOAD_ERRORS, OnnxTagger
        except ImportError as e:
            (LOG.warning if explicit else LOG.debug)(
                "The 'onnx' extra is not installed (%s); the 'auto' engine falls back to Brill or the 'rules' engine.", e)
            return
        for model, revision in models:
            try:
                self._onnx = OnnxTagger.load(model, revision)
                return
            except ImportError as e:  # a package that the feature spec needs, for example tugamorph
                (LOG.warning if explicit else LOG.debug)(
                    "ONNX model %s needs a package that is not installed (%s); the 'auto' engine tries "
                    "the next model, then Brill or the 'rules' engine.", model, e)
            # OSError covers missing files and the Hugging Face network and offline errors.
            except (OSError, ValueError, KeyError, *LOAD_ERRORS) as e:
                LOG.warning("ONNX model %s did not load (%s: %s); the 'auto' engine tries the next model, "
                            "then Brill or the 'rules' engine.", model, type(e).__name__, e)

    def load_lexicon(self, strict: bool = True):
        try:
            from tugalex import TugaLexicon
            self._lexicon = TugaLexicon()
        except ImportError:
            if strict:
                raise

    def tag_stanza(self, sentence: str) -> List[Tuple[str, str]]:
        """Tag a sentence with the Stanza pipeline; returns one (surface token, UPOS) pair per token.

        A multiword token ("do") takes the UPOS of its first word, as in the `rules` and `onnx` engines.
        """
        if self._stanza is None:
            self.load_stanza(self._stanza_lang, strict=True)
        doc = self._stanza(sentence)
        return [(token.text, token.words[0].upos) for sent in doc.sentences for token in sent.tokens]

    def load_spacy(self, spacy_model: str = "pt_core_news_lg", strict: bool = True):
        """Load the spaCy model into `self._spacy`. Non-strict loads leave it None on failure."""
        try:
            import spacy
            self._spacy = spacy.load(spacy_model, disable=["ner", "parser"])
        except (ImportError, OSError):
            if strict:
                raise

    def load_stanza(self, lang: str = "pt", strict: bool = True):
        """Load the Stanza tokenize and POS pipeline into `self._stanza`.

        The Portuguese models download on first use (a few hundred MB).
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
        """Load the Brill tagger into `self._brill`.

        A non-strict load leaves it unset on failure: a debug message for ImportError (`nltk` or
        `brill-postagger` missing), one warning for OSError, UnpicklingError, EOFError, AttributeError
        or LookupError.
        """
        try:
            from brill_postaggers import BrillPostagger
            self._brill = BrillPostagger.from_pretrained("pt")
        except ImportError as e:
            if strict:
                raise
            LOG.debug("The 'brill' extra is not installed (%s); the 'auto' engine uses the 'rules' engine.", e)
        except (OSError, EOFError, pickle.UnpicklingError, AttributeError, LookupError) as e:
            if strict:
                raise
            LOG.warning("The Brill model did not load (%s: %s); the 'auto' engine uses the 'rules' engine.",
                        type(e).__name__, e)

    def tag(self, sentence: str) -> List[Tuple[str, str]]:
        """Tag a sentence with the configured engine; returns (token, tag) pairs."""
        engines = {
            "auto": self.tag_auto,
            "onnx": self.tag_onnx,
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
        """Tag with the ONNX model, else the Brill tagger, else the rules engine; the first that loaded."""
        if self._onnx is not None:
            return self._onnx.tag(sentence)
        if self._brill is not None:
            return self.tag_brill(sentence)
        return self.tag_rules(sentence)

    def tag_onnx(self, sentence: str) -> List[Tuple[str, str]]:
        """Tag a sentence with the ONNX model."""
        return self._onnx.tag(sentence)

    def tag_brill(self, sentence: str) -> List[Tuple[str, str]]:
        """Tag a sentence with the Brill tagger, loading it on first use."""
        if self._brill is None:
            self.load_brill(strict=True)
        tokens = [m.group() for m in tokenize(sentence)]
        return tag_surface(tokens, lambda words: [tag for _, tag in self._brill.tag(words)])

    def tag_spacy(self, sentence: str) -> List[Tuple[str, str]]:
        """Tag a sentence with the spaCy model, loading it on first use."""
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
        for word in sentence.lower().replace(".", " .").replace("!", " !").replace("?", " ?").split():
            if word in _data.AMBIGUOUS_POS:
                # TODO: how to choose postag? use surrounding context
                tagged.append((word, _data.AMBIGUOUS_POS[word][0]))
            else:
                tagged.append((word, self._guess_pos(word)))
        return tagged

    @classmethod
    def tag_dummy(cls, sentence: str) -> List[Tuple[str, str]]:
        """Tag each token with the heuristic: tables, then tugamorph, then suffixes."""
        return [(m.group(), cls._guess_pos(m.group())) for m in tokenize(sentence)]

    @staticmethod
    def _guess_pos(word: str) -> str:
        """Heuristic UPOS guess for one word."""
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