"""Pure-Python WordPiece encoder for the BertNormalizer, BertPreTokenizer and WordPiece model of a `tokenizer.json`."""
import json
import re
import unicodedata
from functools import lru_cache
from typing import Dict, List

# Characters the Hugging Face BertNormalizer surrounds with spaces when handle_chinese_chars is on.
CJK_RANGES = ((0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0x20000, 0x2A6DF), (0x2A700, 0x2B73F), (0x2B740, 0x2B81F),
              (0x2B920, 0x2CEAF), (0xF900, 0xFAFF), (0x2F800, 0x2FA1F))
WHITESPACE = frozenset("\t\n\x0b\x0c\r \x85\xa0            "
                       "    　")
OTHER = frozenset(("Cc", "Cf", "Cs", "Co"))
# Format characters that the Unicode tables of `tokenizers` do not know: it keeps them, so they become [UNK].
KEPT = frozenset(map(chr, (0x890, 0x891, 0x8E2, 0x110CD, *range(0x13430, 0x13440))))


def is_cjk(c: str) -> bool:
    return any(lo <= ord(c) <= hi for lo, hi in CJK_RANGES)


def is_punctuation(c: str) -> bool:
    return c.isascii() and not c.isalnum() and c > " " and c != "\x7f" or unicodedata.category(c).startswith("P")


class WordPieceTokenizer:
    """Encodes one word at a time like `tokenizers`: normalize, split on whitespace and punctuation, WordPiece.

    Reads the options that the Bosque BERTimbau `tokenizer.json` sets and raises ValueError for any other component.
    """

    def __init__(self, spec: dict):
        norm, pre, model = spec["normalizer"], spec["pre_tokenizer"], spec["model"]
        if norm["type"] != "BertNormalizer" or pre["type"] != "BertPreTokenizer" or model["type"] != "WordPiece":
            raise ValueError("Only BertNormalizer, BertPreTokenizer and WordPiece are supported")
        self.clean_text = norm["clean_text"]
        self.chinese = norm["handle_chinese_chars"]
        self.lowercase = norm["lowercase"]
        strip = norm["strip_accents"]
        self.strip_accents = self.lowercase if strip is None else strip
        self.vocab: Dict[str, int] = model["vocab"]
        self.prefix: str = model["continuing_subword_prefix"]
        self.max_chars: int = model["max_input_chars_per_word"]
        self.unk: int = self.vocab[model["unk_token"]]
        added = {t["content"]: t["id"] for t in spec["added_tokens"]}
        self.added = added
        self.added_re = re.compile("|".join(re.escape(t) for t in sorted(added, key=len, reverse=True))) if added else None
        self.encode = lru_cache(maxsize=65536)(self._encode)

    @classmethod
    def from_file(cls, path: str) -> "WordPieceTokenizer":
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    @classmethod
    def from_json(cls, text: str) -> "WordPieceTokenizer":
        return cls(json.loads(text))

    def token_to_id(self, token: str) -> int:
        return self.added.get(token, self.vocab.get(token))

    def _normalize(self, text: str) -> str:
        out = []
        for c in text:
            if self.clean_text:
                if c == "\0" or c == "�" or (c not in "\t\n\r" and unicodedata.category(c) in OTHER and c not in KEPT):
                    continue
                if c in WHITESPACE:
                    c = " "
            if self.chinese and is_cjk(c):
                c = f" {c} "
            out.append(c)
        text = "".join(out)
        if self.strip_accents:
            text = "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")
        return text.lower() if self.lowercase else text

    def _pre_tokenize(self, text: str) -> List[str]:
        pieces, current = [], []
        for c in text:
            if c in WHITESPACE or is_punctuation(c):
                if current:
                    pieces.append("".join(current))
                    current = []
                if c not in WHITESPACE:
                    pieces.append(c)
            else:
                current.append(c)
        if current:
            pieces.append("".join(current))
        return pieces

    def _wordpiece(self, word: str) -> List[int]:
        if len(word) > self.max_chars:
            return [self.unk]
        ids, start = [], 0
        while start < len(word):
            end = len(word)
            while end > start:
                piece = word[start:end] if start == 0 else self.prefix + word[start:end]
                if piece in self.vocab:
                    ids.append(self.vocab[piece])
                    break
                end -= 1
            else:
                return [self.unk]
            start = end
        return ids

    def _encode(self, word: str) -> List[int]:
        """Ids of one word, without [CLS] and [SEP]; empty when nothing is left after normalizing."""
        ids, last = [], 0
        spans = list(self.added_re.finditer(word)) if self.added_re else []
        for m in spans + [None]:
            plain = word[last:m.start() if m else len(word)]
            for piece in self._pre_tokenize(self._normalize(plain)):
                ids.extend(self._wordpiece(piece))
            if m:
                ids.append(self.added[m.group()])
                last = m.end()
        return ids
