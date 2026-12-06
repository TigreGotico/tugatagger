"""Versioned feature specs shared by the ONNX engine and the training scripts.

A spec maps the tokens of one sentence to an int64 array `[n_tokens, n_slots]`.
Each cell is a hashed feature id in `[0, dim)`. The hash is CRC-32 of
`"<slot>=<value>"` in UTF-8, so ids are the same in every process and on every
platform. Any change to a spec's output needs a new spec name.
"""
import zlib
from functools import lru_cache
from typing import Callable, Dict, List, Tuple

import numpy as np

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


def morph_v1(tokens: List[str], dim: int) -> np.ndarray:
    """window-v1 plus tugamorph analyses of w-1, w0 and w+1: 30 slots. Needs tugamorph."""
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
    return _hash_rows(rows, dim, MORPH_V1_SLOTS)


WINDOW_V1_SLOTS = 20
MORPH_V1_SLOTS = 30

SPEC_SLOTS: Dict[str, int] = {"window-v1": WINDOW_V1_SLOTS, "morph-v1": MORPH_V1_SLOTS}

SPECS: Dict[str, Callable[..., np.ndarray]] = {"window-v1": window_v1, "morph-v1": morph_v1}

# Specs whose ids depend on an installed package: tagger.json records its version.
SPEC_PACKAGES: Dict[str, str] = {"morph-v1": "tugamorph"}


def get_spec(name: str) -> Callable[..., np.ndarray]:
    """The spec function for `name`; an unknown name raises ValueError."""
    if name not in SPECS:
        raise ValueError(f"Unknown feature spec '{name}'. Known specs: {sorted(SPECS)}")
    return SPECS[name]
