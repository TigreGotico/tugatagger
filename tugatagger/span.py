import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

_ABBREVIATIONS = json.loads(
    (Path(__file__).parent / "data" / "abbreviations.json").read_text(encoding="utf-8"))["abbreviations"]

_CONTRACTIONS = json.loads(
    (Path(__file__).parent / "data" / "contractions.json").read_text(encoding="utf-8"))["contractions"]

NUMBER = r"\d+(?:[.,:/-]\d+)*"
# A final full stop, comma or bracket after an address belongs to the sentence.
ADDRESS = r"(?:https?://|www\.)\S*[^\s.,;:!?)\]}'\"»]|[\w.+-]+@\w[\w-]*(?:\.[\w-]+)+"
# Hashtags, mentions and cashtags ("$PETR4") of tweets are one token each.
SOCIAL = r"[#@][^\W\d_]\w*|\$[^\W\d_]+\d{1,2}(?!\w)"
# One token as in the UD treebanks: ":)", ":D", ",)", "=>", "(...)" and "[...]".
EMOTICON = r"(?<!\S)(?:[:;=]-?[()DPp]|,\)|=>)(?!\w)|\(\.\.\.\)|\[\.\.\.\]"
# A currency sign before an amount: "R$ 5", "US$ 5".
CURRENCY = r"(?<!\w)(?:US|CR|Cr|R)\$"
# Letters and digits in one word, but "v1.2.3" is a letter and a number: "PETR4", "16h", "22h27", "1º", "sub-18", "HIV-1".
ALNUM = (r"\d+(?:[.,]\d+)*(?:[^\W\d_]|°)[^\W_]*(?:,\d+[^\W_]*)*"
         r"|[^\W\d_]+(?:-[^\W\d_]+)*-?\d[^\W_]*(?:-[^\W_]+)*(?![.,]\d)")

# The UD Portuguese treebanks keep the final full stop of an abbreviation, also at the end
# of a sentence ("a francesa Aerospatiale S.A."). An enclitic pronoun that follows a space
# ("dá -lo") is one token.
_TOKEN = re.compile(
    ADDRESS
    + "|" + SOCIAL
    + "|" + EMOTICON
    + "|" + CURRENCY
    + "|" + ALNUM
    + "|" + NUMBER
    + r"|(?<![^\W_])(?:"
    + r"[^\W\d_]{1,3}(?:\.(?![A-ZÀ-ÖØ-Þ][^\W\d_])[^\W\d_]{1,3})+\.?"
    + "|" + "|".join(map(re.escape, sorted(_ABBREVIATIONS, key=len, reverse=True)))
    + r"|[A-ZÀ-ÖØ-Þ]\.(?=\s+(?:[^\W\d_]|--?\s))"
    + r")"
    + r"|[^\W\d_]+(?:/[^\W\d_]+)+"
    + r"|(?<!\w)[cp]/(?!\w)"
    + r"|\A[a-z]\)"
    + r"|[^\W\d_]+-(?=\s)"
    + r"|[^\W\d_]+(?:[-'’][^\W\d_]+)*"
    + r"|(?<=\s)-[^\W\d_]+"
    + r"|([^\w\s])\1+"
    + r"|[^\w\s]|_"
)


@dataclass(frozen=True)
class Span:
    """One token. `text` equals `input[start:end]`.

    `source` names the evidence that set `upos`: "closed", "lexicon", "morph",
    "context", "suffix" or "default". `feats` holds the UD FEATS the engine reads
    ({} when it reads none) and is None when the engine cannot read any.
    """

    text: str
    start: int
    end: int
    upos: str
    lemma: Optional[str] = None
    features: Dict[str, object] = field(default_factory=dict)
    source: str = "default"
    feats: Optional[Dict[str, str]] = None


def tokenize(text: str) -> List[re.Match]:
    return list(_TOKEN.finditer(text))


# Infinitives lose the final r before lo/la/los/las: "fazê-lo" is "fazer" + "lo". A one or
# two letter head ("dá-lo", "vê-lo") is a finite form and stays, except "pô-lo" (pôr). A finite form of
# three or more letters ("trá-lo" from "traz") still reads as an infinitive.
_INFINITIVE_ENDINGS = {"á": "ar", "ê": "er", "í": "ir", "ô": "or"}
# Combined clitics: "lho" is "lhe" + "o", "mo" is "me" + "o", "to" is "te" + "o".
_COMBINED = {("lh" if full == "lhe" else full[0]) + art: (full, art)
             for full in ("lhe", "me", "te") for art in ("o", "a", "os", "as")}
_ENCLITIC_FORMS = frozenset(
    "me te se o a os as lo la los las lhe lhes nos vos no na nas".split()) | frozenset(_COMBINED)


def split_words(token: str) -> List[str]:
    """The UD syntactic words of one surface token; the token itself when it is one word.

    A preposition contraction ("do" is "de o") splits by `data/contractions.json`. A verb with
    enclitics ("Vi-o", "dei-lho") splits at the hyphens, as in the UD Portuguese treebanks
    except CINTIL; a combined clitic gives two words ("lho" is "lhe o"). A mesoclitic form
    ("far-se-á") and a hyphenated word whose tail is no clitic stay whole. Capital letters
    carry over to the first word, or to every word of an upper case token.
    """
    parts = _CONTRACTIONS.get(token.lower())
    if parts is None:
        parts = _split_clitics(token)
        return parts if parts else [token]
    if len(token) > 1 and token.isupper():
        return [p.upper() for p in parts]
    return [parts[0].capitalize() if token[0].isupper() else parts[0], *parts[1:]]


def tag_surface(tokens: List[str], tag_words: Callable[[List[str]], List[str]]) -> List[Tuple[str, str]]:
    """(surface token, tag) pairs from an engine trained on UD syntactic words.

    `tag_words` takes the syntactic words of all tokens and returns one tag per word. A surface
    token keeps the tag of its first word ("do" is "de o", so it gets the tag of "de").
    """
    words, first = [], []
    for token in tokens:
        first.append(len(words))
        words.extend(split_words(token))
    tags = tag_words(words)
    return [(token, tags[k]) for token, k in zip(tokens, first)]


def _split_clitics(token: str) -> List[str]:
    head, *tail = token.split("-")
    if not head or not tail or not all(t.lower() in _ENCLITIC_FORMS for t in tail):
        return []
    if tail[0].lower() in ("lo", "la", "los", "las"):
        if head.lower() == "pô":
            head = head[:-1] + "ôr"
        elif len(head) > 2 and head[-1].lower() in _INFINITIVE_ENDINGS:
            head = head[:-1] + _INFINITIVE_ENDINGS[head[-1].lower()]
    words = [head]
    for t in tail:
        words.extend(_COMBINED.get(t.lower(), (t.lower(),)))
    return words
