"""space/fixture.json matches the Python tokenizer and features, so space/features.js can be checked against it."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("huggingface_hub")

SPACE = Path(__file__).parents[1] / "space"


def load(name):
    spec = importlib.util.spec_from_file_location(name, SPACE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


make_fixture = load("make_fixture")
build = load("build")
FIXTURE = json.loads((SPACE / "fixture.json").read_text(encoding="utf-8"))
REGENERATE = "Run `.venv/bin/python space/make_fixture.py` and update space/features.js to match."


def test_fixture_covers_the_sentence_list():
    assert [s["text"] for s in FIXTURE["sentences"]] == make_fixture.SENTENCES


@pytest.mark.parametrize("entry", FIXTURE["sentences"], ids=lambda e: e["text"][:30])
def test_tokens_words_and_window_ids_match_python(entry):
    fresh = make_fixture.static_part(entry["text"])
    for key in ("tokens", "words", "window_ids"):
        assert entry[key] == fresh[key], f"{key} of {entry['text']!r} changed. {REGENERATE}"


def test_wordpiece_chunks_match_python():
    revision = FIXTURE["revision"]
    tokenizer = make_fixture.load_tokenizer(revision)
    for entry in FIXTURE["sentences"]:
        assert entry["wordpiece"] == make_fixture.wordpiece_part(entry, tokenizer), \
            f"WordPiece ids of {entry['text']!r} changed. {REGENERATE}"


def test_data_files_match_the_package():
    assert json.loads((SPACE / "data.json").read_text(encoding="utf-8")) == build.tokenizer_data()
    version = json.loads((SPACE / "version.json").read_text(encoding="utf-8"))
    current = build.version_info()
    assert {k: version[k] for k in ("models_repo", "models_revision")} == \
        {k: current[k] for k in ("models_repo", "models_revision")}
    assert FIXTURE["revision"] == version["models_revision"]
