"""The pure-Python WordPiece encoder gives the ids of the `tokenizers` package, which the package does not import."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tugatagger import DEFAULT_MODELS
from tugatagger.wordpiece import WordPieceTokenizer

FIXTURE = Path(__file__).parent / "fixtures" / "wordpiece_bosque.json"
FOLDER, REVISION = DEFAULT_MODELS[0]
REPO = "TigreGotico/tugatagger-models"
SOURCES = Path(__file__).parents[1] / "tugatagger"


def spec(vocab, lowercase=False, strip_accents=None):
    return {"normalizer": {"type": "BertNormalizer", "clean_text": True, "handle_chinese_chars": True,
                           "strip_accents": strip_accents, "lowercase": lowercase},
            "pre_tokenizer": {"type": "BertPreTokenizer"},
            "added_tokens": [{"id": 1, "content": "[UNK]"}],
            "model": {"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##",
                      "max_input_chars_per_word": 5, "vocab": {t: i for i, t in enumerate(vocab)}}}


VOCAB = ["[PAD]", "[UNK]", "a", "b", "ab", "##b", "##c", "$", "R", "é", "e", "日", "É"]


def encode(word, **options):
    tokenizer = WordPieceTokenizer(spec(VOCAB, **options))
    return [VOCAB[i] for i in tokenizer.encode(word)]


def test_punctuation_splits_inside_a_word_and_ascii_symbols_count():
    assert encode("R$a") == ["R", "$", "a"]


def test_greedy_longest_match_with_continuation_prefix():
    assert encode("abc") == ["ab", "##c"]
    assert encode("abx") == ["[UNK]"]


def test_word_longer_than_the_limit_is_one_unk_and_the_limit_itself_is_not():
    assert encode("abbbb") == ["ab", "##b", "##b", "##b"]
    assert encode("abbbbb") == ["[UNK]"]


def test_control_and_zero_width_characters_are_dropped_and_whitespace_splits():
    assert encode("a\u200bb\x01") == ["ab"]
    assert encode("a\u00a0b") == ["a", "b"]


def test_cjk_is_isolated():
    assert encode("a日b") == ["a", "日", "b"]


def test_accents_follow_lowercase_unless_set():
    assert encode("É") == ["É"]
    assert encode("É", lowercase=True) == ["e"]
    assert encode("É", lowercase=True, strip_accents=False) == ["é"]
    assert encode("É", strip_accents=True) == ["[UNK]"]  # "E" is not in the vocabulary


def test_other_components_are_refused():
    bad = spec(VOCAB)
    bad["pre_tokenizer"] = {"type": "Whitespace"}
    with pytest.raises(ValueError):
        WordPieceTokenizer(bad)


@pytest.mark.parametrize("module", ["tugatagger", "tugatagger.features", "tugatagger.onnx_engine", "tugatagger.wordpiece"])
def test_package_imports_with_tokenizers_blocked(module):
    code = f"import sys; sys.modules['tokenizers'] = None; import {module}"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_no_source_file_names_the_tokenizers_package_or_the_bert_extra():
    for path in SOURCES.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "from tokenizers" not in text and "import tokenizers" not in text, path
        assert "tugatagger[bert]" not in text, path


@pytest.fixture(scope="module")
def model_folder():
    hub = pytest.importorskip("huggingface_hub")
    path = hub.hf_hub_download(repo_id=REPO, filename=f"{FOLDER}/tokenizer.json", revision=REVISION)
    return Path(path).parent


def test_ids_equal_the_tokenizers_package_on_the_fixture(model_folder):
    pairs = json.loads(FIXTURE.read_text(encoding="utf-8"))["pairs"]
    tokenizer = WordPieceTokenizer.from_file(str(model_folder / "tokenizer.json"))
    assert len(pairs) > 400
    wrong = [(word, ids, tokenizer.encode(word)) for word, ids in pairs if tokenizer.encode(word) != ids]
    assert wrong == []


def test_tags_a_sentence_with_the_real_model_and_tokenizers_blocked():
    pytest.importorskip("onnxruntime")
    code = ("import sys; sys.modules['tokenizers'] = None\n"
            "from tugatagger.onnx_engine import OnnxTagger\n"
            f"tagger = OnnxTagger.load({FOLDER!r}, {REVISION!r})\n"
            "print([tag for _, tag in tagger.tag('O gato viu-o do muro.')])")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "['DET', 'NOUN', 'VERB', 'ADP', 'NOUN', 'PUNCT']"
