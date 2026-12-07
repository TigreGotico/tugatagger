"""Versioned feature specs shared by the ONNX engine and the training scripts.

A spec maps the tokens of one sentence to an int64 array `[n_tokens, n_slots]`. The spec `chars-v1` gives a dict of named arrays instead, and `wordpiece-v1` a list of such dicts.
Each cell is a hashed feature id in `[0, dim)`. The hash is CRC-32 of
`"<slot>=<value>"` in UTF-8, so ids are the same in every process and on every
platform. Any change to a spec's output needs a new spec name.
"""
import zlib
from functools import lru_cache
from typing import Callable, Dict, List, Tuple, Union

import numpy as np

from tugatagger._data import AMBIGUOUS_POS

_PAD_LEFT = ("<s2>", "<s1>")
_PAD_RIGHT = ("</s1>", "</s2>")


def _shape(word: str) -> str:
    """`Lisboa` -> `Xx`, `2024` -> `d`, `guarda-chuva` -> `x-x`."""
    out = []
    for ch in word:
        c = "X" if ch.isupper() else "x" if ch.isalpha() else "d" if ch.isdigit() else ch
        if not out or out[-1] != c:
            out.append(c)
    return "".join(out)


def _token_features(lower: List[str], words: List[str], i: int) -> List[str]:
    word, low = words[i], lower[i]
    return [
        "bias",
        f"w-2={lower[i - 2] if i >= 2 else _PAD_LEFT[i]}",
        f"w-1={lower[i - 1] if i >= 1 else _PAD_LEFT[1]}",
        f"w0={low}",
        f"w+1={lower[i + 1] if i + 1 < len(lower) else _PAD_RIGHT[0]}",
        f"w+2={lower[i + 2] if i + 2 < len(lower) else _PAD_RIGHT[i + 2 - len(lower)]}",
        *(f"p{n}={low[:n]}" for n in range(1, 5)),
        *(f"s{n}={low[-n:]}" for n in range(1, 5)),
        f"shape={_shape(word)}",
        f"digit={word.isdigit()}",
        f"punct={not any(ch.isalnum() for ch in word)}",
        f"title={word.istitle()}",
        f"bos={i == 0}",
        f"eos={i == len(words) - 1}",
    ]


def _hash_rows(rows: List[List[str]], dim: int, n_slots: int) -> np.ndarray:
    ids = [[zlib.crc32(f.encode("utf-8")) % dim for f in row] for row in rows]
    return np.array(ids, dtype=np.int64).reshape(len(rows), n_slots)


def window_v1(tokens: List[str], dim: int) -> np.ndarray:
    """Hashed window features: 20 slots per token, ids in `[0, dim)`."""
    lower = [t.lower() for t in tokens]
    return _hash_rows([_token_features(lower, tokens, i) for i in range(len(tokens))], dim, WINDOW_V1_SLOTS)


_NONE_MORPH = ("none",) * 7


@lru_cache(maxsize=None)
def _analyzer():
    from tugamorph import PortugueseMorphAnalyzer
    return PortugueseMorphAnalyzer()


@lru_cache(maxsize=200_000)
def _morph(word: str) -> Tuple[str, ...]:
    """(candidate UPOS set, lemma, gender, number, person, verb form, known) of one word form."""
    from tugamorph import singular
    a = _analyzer().analyze(word)
    if a.pos_tag is None:
        return _NONE_MORPH
    verbal = a.verbal
    cands = {a.pos_tag}
    if verbal is not None and verbal.tense_mood != "none":
        cands.add("VERB")
    is_verb = a.pos_tag in ("VERB", "AUX")
    gender = number = person = "none"
    if verbal is not None and verbal.tense_mood == "participle" and verbal.number:
        gender = "Fem" if verbal.number[0] == "f" else "Masc"
        number = "Plur" if verbal.number.endswith("pl") else "Sing"
    elif is_verb and verbal is not None:
        number = {"sg": "Sing", "pl": "Plur"}.get(verbal.number, "none")
    elif a.pos_tag in ("NOUN", "ADJ", "PROPN", "DET", "PRON"):
        base = singular(a.normalized)
        number = "Plur" if base != a.normalized else "Sing"
        # tugamorph gives no nominal gender: the ending of the singular is a cue only.
        gender = "Fem" if base.endswith("a") else "Masc" if base.endswith("o") else "none"
    if verbal is not None and verbal.person:
        person = f"{verbal.person}{verbal.number or ''}"
    known = (a.lemma_guess is not None or verbal is not None or a.suffix is not None
             or a.pos_tag != "NOUN")
    return ("|".join(sorted(cands)), a.lemma_guess or a.normalized, gender, number, person,
            verbal.tense_mood if verbal is not None else "none", str(known))


def _morph_rows(tokens: List[str]) -> List[List[str]]:
    _analyzer()  # raises ImportError when tugamorph is missing, also for an empty sentence
    lower = [t.lower() for t in tokens]
    morphs = [_morph(t) for t in tokens]
    rows = []
    for i in range(len(tokens)):
        prev_c = morphs[i - 1][0] if i >= 1 else _PAD_LEFT[1]
        next_c = morphs[i + 1][0] if i + 1 < len(tokens) else _PAD_RIGHT[0]
        cands, lemma, gender, number, person, vform, known = morphs[i]
        rows.append([
            *_token_features(lower, tokens, i),
            f"m-1={prev_c}",
            f"m0={cands}",
            f"m+1={next_c}",
            f"lemma={lemma}",
            f"gender={gender}",
            f"number={number}",
            f"person={person}",
            f"vform={vform}",
            f"known={known}",
            f"m0|s3={cands}|{lower[i][-3:]}",
        ])
    return rows


def morph_v1(tokens: List[str], dim: int) -> np.ndarray:
    """window-v1 plus tugamorph analyses of w-1, w0 and w+1: 30 slots. Needs tugamorph."""
    return _hash_rows(_morph_rows(tokens), dim, MORPH_V1_SLOTS)


@lru_cache(maxsize=None)
def _lexicon():
    from tugalex import TugaLexicon
    return TugaLexicon()


@lru_cache(maxsize=200_000)
def _lex_class(low: str) -> str:
    """The sorted UPOS set that the tugalex lexicon allows for a lower-case word, or `none`.

    Only lexicon evidence counts: the readings of the ambiguous-word table, a listed noun gender or
    given name, a toponym, a deverbal noun or its source verb, and a gentilic. No treebank tag enters.
    """
    lex = _lexicon()
    tags = set(AMBIGUOUS_POS.get(low, ()))
    if lex.listed_noun_gender(low) or lex.source_verb(low):
        tags.add("NOUN")
    if lex.is_toponym(low) or lex.get_given_name_gender(low):
        tags.add("PROPN")
    if lex.deverbal_nouns(low):
        tags.add("VERB")
    if lex.gentilic(low):
        tags.update(("NOUN", "ADJ"))
    return "|".join(sorted(tags)) or "none"


def lex_v1(tokens: List[str], dim: int) -> np.ndarray:
    """morph-v1 plus tugalex ambiguity classes at offsets -2..+2 and two class pairs: 37 slots.

    Needs tugamorph and tugalex.
    """
    _lexicon()  # raises ImportError when tugalex is missing, also for an empty sentence
    morph_rows = _morph_rows(tokens)
    classes = [_lex_class(t.lower()) for t in tokens]
    padded = [*_PAD_LEFT, *classes, *_PAD_RIGHT]
    rows = []
    for i, row in enumerate(morph_rows):
        c2, c1, c0, n1, n2 = padded[i:i + 5]
        rows.append([
            *row,
            f"lex-2={c2}", f"lex-1={c1}", f"lex0={c0}", f"lex+1={n1}", f"lex+2={n2}",
            f"lex0,+1={c0},{n1}", f"lex-1,0={c1},{c0}",
        ])
    return _hash_rows(rows, dim, LEX_V1_SLOTS)


CHARS_V1_WIDTH = 24
CHAR_PAD, CHAR_UNK = 0, 1


def chars_v1(tokens: List[str], dim: int, chars: str) -> Dict[str, np.ndarray]:
    """Inputs of the char BiLSTM model: `chars` [n_tokens, 24] int64 and `words` [n_tokens] int64.

    A char id is 2 plus the index of the char in the vocabulary `chars` (0 pads, 1 is unknown). A word
    is cut to its first 24 chars. A word id is the CRC-32 of the lower-case word in UTF-8, modulo `dim`.
    """
    index = {c: i + 2 for i, c in enumerate(chars)}
    ids = np.zeros((len(tokens), CHARS_V1_WIDTH), np.int64)
    for row, token in zip(ids, tokens):
        for k, c in enumerate(token[:CHARS_V1_WIDTH]):
            row[k] = index.get(c, CHAR_UNK)
    words = np.array([zlib.crc32(t.lower().encode("utf-8")) % dim for t in tokens], np.int64)
    return {"chars": ids, "words": words}


def chars_morph_v1(tokens: List[str], dim: int, chars: str) -> Dict[str, np.ndarray]:
    """chars-v1 plus `morph` [n_tokens, 30] int64, the ids of morph-v1. Needs tugamorph."""
    return {**chars_v1(tokens, dim, chars), "morph": morph_v1(tokens, dim)}


def require_tokenizers():
    """Raise an ImportError that names the `bert` extra when `tokenizers` is missing."""
    try:
        import tokenizers  # noqa: F401
    except ImportError as e:
        raise ImportError("The wordpiece-v1 spec needs the `tokenizers` package: pip install 'tugatagger[bert]'") from e


def load_tokenizer(path: str):
    """The WordPiece tokenizer in the `tokenizer.json` at `path`. Needs the `bert` extra."""
    require_tokenizers()
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(path)
    # tokenizers 1.0 splits the editable `Tokenizer` from the `CompiledTokenizer` that encodes
    return tokenizer.compile() if hasattr(tokenizer, "compile") else tokenizer


def wordpiece_v1(tokens: List[str], tokenizer, max_positions: int) -> List[Dict[str, np.ndarray]]:
    """Inputs of a BERT model, one dict for each run of whole words that fits in `max_positions` pieces.

    `input_ids` and `attention_mask` are int64 `[n_pieces]` with [CLS] first and [SEP] last. `first` is int64
    `[n_words]`: the index in `input_ids` of the first piece of each word of the chunk. A word that gives no
    piece becomes [UNK]; a word with more pieces than fit is cut. The chunks hold the words in order.
    """
    cls, sep, unk = (tokenizer.token_to_id(t) for t in ("[CLS]", "[SEP]", "[UNK]"))
    room = max_positions - 2
    chunks, ids, first = [], [], []

    def close():
        if first:
            ids_all = np.array([cls, *ids, sep], np.int64)
            chunks.append({"input_ids": ids_all, "attention_mask": np.ones(len(ids_all), np.int64),
                           "first": np.array(first, np.int64)})

    for encoding in tokenizer.encode_batch(tokens, add_special_tokens=False):
        pieces = (encoding.ids or [unk])[:room]
        if len(ids) + len(pieces) > room:
            close()
            ids, first = [], []
        first.append(len(ids) + 1)
        ids.extend(pieces)
    close()
    return chunks


WINDOW_V1_SLOTS = 20
MORPH_V1_SLOTS = 30
LEX_V1_SLOTS = 37

SPEC_SLOTS: Dict[str, int] = {"window-v1": WINDOW_V1_SLOTS, "morph-v1": MORPH_V1_SLOTS, "lex-v1": LEX_V1_SLOTS}

SPECS: Dict[str, Callable[..., Union[np.ndarray, Dict[str, np.ndarray]]]] = {"window-v1": window_v1, "morph-v1": morph_v1, "lex-v1": lex_v1,
                                       "chars-v1": chars_v1, "chars-morph-v1": chars_morph_v1,
                                       "wordpiece-v1": wordpiece_v1}

# Specs whose ids depend on installed packages: tagger.json records their versions.
SPEC_PACKAGES: Dict[str, Tuple[str, ...]] = {"morph-v1": ("tugamorph",), "lex-v1": ("tugamorph", "tugalex"),
                                         "chars-morph-v1": ("tugamorph",)}


def get_spec(name: str) -> Callable[..., Union[np.ndarray, Dict[str, np.ndarray]]]:
    """The spec function for `name`; an unknown name raises ValueError."""
    if name not in SPECS:
        raise ValueError(f"Unknown feature spec '{name}'. Known specs: {sorted(SPECS)}")
    return SPECS[name]
