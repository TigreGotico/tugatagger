"""Versioned feature specs shared by the ONNX engine and the training scripts.

A spec maps the tokens of one sentence to an int64 array `[n_tokens, n_slots]`.
Each cell is a hashed feature id in `[0, dim)`. The hash is CRC-32 of
`"<slot>=<value>"` in UTF-8, so ids are the same in every process and on every
platform. Any change to a spec's output needs a new spec name.
"""
import zlib
from typing import Callable, Dict, List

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


def window_v1(tokens: List[str], dim: int) -> np.ndarray:
    """Hashed window features: 20 slots per token, ids in `[0, dim)`."""
    lower = [t.lower() for t in tokens]
    rows = [[zlib.crc32(f.encode("utf-8")) % dim for f in _token_features(lower, tokens, i)]
            for i in range(len(tokens))]
    return np.array(rows, dtype=np.int64).reshape(len(tokens), WINDOW_V1_SLOTS)


WINDOW_V1_SLOTS = 20

SPECS: Dict[str, Callable[..., np.ndarray]] = {"window-v1": window_v1}


def get_spec(name: str) -> Callable[..., np.ndarray]:
    """The spec function for `name`; an unknown name raises ValueError."""
    if name not in SPECS:
        raise ValueError(f"Unknown feature spec '{name}'. Known specs: {sorted(SPECS)}")
    return SPECS[name]
