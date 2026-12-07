"""`load_tokenizer` and `wordpiece_v1` on a `tokenizer.json`, with no torch or transformers (tokenizers 0.23 and 1.0)."""
import numpy as np
import pytest

pytest.importorskip("tokenizers")

from tokenizers import Tokenizer, models, normalizers, pre_tokenizers  # noqa: E402

from tugatagger.features import load_tokenizer, wordpiece_v1  # noqa: E402

VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "o", "gato", "preto", "come", "peixe", ".", "##s", "pre", "##to"]


@pytest.fixture
def tokenizer(tmp_path):
    tok = Tokenizer(models.WordPiece({t: i for i, t in enumerate(VOCAB)}, unk_token="[UNK]"))
    tok.normalizer = normalizers.BertNormalizer(lowercase=False)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.save(str(tmp_path / "tokenizer.json"))
    return load_tokenizer(str(tmp_path / "tokenizer.json"))


def test_first_piece_alignment(tokenizer):
    (chunk,) = wordpiece_v1(["o", "gatos", "pretos", "xyz", "."], tokenizer, 64)
    assert [VOCAB[i] for i in chunk["input_ids"]] == ["[CLS]", "o", "gato", "##s", "preto", "##s", "[UNK]", ".", "[SEP]"]
    assert chunk["first"].tolist() == [1, 2, 4, 6, 7]
    assert chunk["input_ids"].dtype == np.int64


def test_long_sentence_is_chunked_by_whole_words(tokenizer):
    chunks = wordpiece_v1(["gatos"] * 5 + ["."], tokenizer, 6)
    assert [len(c["first"]) for c in chunks] == [2, 2, 2]
