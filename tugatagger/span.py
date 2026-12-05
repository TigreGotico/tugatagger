import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

_ABBREVIATIONS = json.loads(
    (Path(__file__).parent / "data" / "abbreviations.json").read_text(encoding="utf-8"))["abbreviations"]

NUMBER = r"\d+(?:[.,:/-]\d+)*"
# A final full stop, comma or bracket after an address belongs to the sentence.
ADDRESS = r"(?:https?://|www\.)\S*[^\s.,;:!?)\]}'\"»]|[\w.+-]+@\w[\w-]*(?:\.[\w-]+)+"

# The UD Portuguese treebanks keep the final full stop of an abbreviation, also at the end
# of a sentence ("a francesa Aerospatiale S.A."). An enclitic pronoun that follows a space
# ("dá -lo") is one token.
_TOKEN = re.compile(
    ADDRESS
    + "|" + NUMBER
    + r"|(?<![^\W_])(?:"
    + r"[^\W\d_]{1,3}(?:\.(?![A-ZÀ-ÖØ-Þ][^\W\d_])[^\W\d_]{1,3})+\.?"
    + "|" + "|".join(map(re.escape, sorted(_ABBREVIATIONS, key=len, reverse=True)))
    + r"|[A-ZÀ-ÖØ-Þ]\.(?=\s+[^\W\d_])"
    + r")"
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
