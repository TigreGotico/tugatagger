import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

# Number, word (hyphen and apostrophe joined parts stay together), enclitic
# pronoun that follows a space ("dá -lo"), then any single other character.
_TOKEN = re.compile(
    r"\d+(?:[.,]\d+)*"
    r"|[^\W\d_]+(?:[-'’][^\W\d_]+)*"
    r"|(?<=\s)-[^\W\d_]+"
    r"|[^\w\s]|_"
)


@dataclass(frozen=True)
class Span:
    """One token. `text` equals `input[start:end]`.

    `source` names the evidence that set `upos`: "closed", "lexicon", "morph",
    "context", "suffix" or "default".
    """

    text: str
    start: int
    end: int
    upos: str
    lemma: Optional[str] = None
    features: Dict[str, object] = field(default_factory=dict)
    source: str = "default"


def tokenize(text: str) -> List[re.Match]:
    return list(_TOKEN.finditer(text))
