import re
import sys

import pytest
from conftest import PUBLISHED_DEFAULT_MODELS

from tugatagger.onnx_engine import DEFAULT_REPO, OnnxTagger, resolve_model


def test_default_models_pin_a_folder_and_a_full_commit_sha_of_the_models_repo():
    assert DEFAULT_REPO == "TigreGotico/tugatagger-models"
    assert [folder for folder, _ in PUBLISHED_DEFAULT_MODELS] == [
        "bertimbau-base-ud-equal-int8", "bertimbau-base-ud-bosque-int8", "linearsvc-morph-v1-clean",
        "linearsvc-window-v1-clean-2e16-int16"]
    assert {revision for _, revision in PUBLISHED_DEFAULT_MODELS} == {"a1f5c845e91182a577bad405d61fe810307c4055"}
    for folder, revision in PUBLISHED_DEFAULT_MODELS:
        assert re.fullmatch(r"[a-z0-9][a-z0-9.-]*", folder)
        assert re.fullmatch(r"[0-9a-f]{40}", revision)


def test_existing_directory_is_local_even_when_it_looks_like_a_folder(tmp_path, monkeypatch):
    (tmp_path / "linearsvc-morph-v1-clean").mkdir()
    monkeypatch.chdir(tmp_path)
    assert resolve_model("linearsvc-morph-v1-clean") == (None, "linearsvc-morph-v1-clean")
    assert resolve_model(str(tmp_path)) == (None, str(tmp_path))


def test_bare_name_is_a_folder_of_the_default_repo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert resolve_model("bertimbau-base-bosque") == ("TigreGotico/tugatagger-models", "bertimbau-base-bosque")


def test_three_parts_are_owner_repo_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert resolve_model("me/models/small") == ("me/models", "small")


def test_two_parts_that_are_no_directory_raise(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError):
        resolve_model("owner/repo")


def test_download_asks_for_the_folder_path_at_the_revision(tmp_path, monkeypatch):
    import huggingface_hub
    calls = []

    def fake_download(repo_id, filename, revision=None):
        calls.append((repo_id, filename, revision))
        raise OSError("stop")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(OSError):
        OnnxTagger.load("linearsvc-morph-v1-clean", "a" * 40)
    assert calls == [("TigreGotico/tugatagger-models", "linearsvc-morph-v1-clean/tagger.json", "a" * 40)]
    calls.clear()
    with pytest.raises(OSError):
        OnnxTagger.load("me/models/small", None)
    assert calls == [("me/models", "small/tagger.json", None)]


def test_auto_offline_logs_one_warning_for_each_model(monkeypatch, caplog):
    import logging

    import huggingface_hub

    import tugatagger
    from tugatagger import TugaTagger

    def offline(repo_id, filename, revision=None):
        raise OSError("offline")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", offline)
    monkeypatch.setattr(tugatagger, "DEFAULT_MODELS", PUBLISHED_DEFAULT_MODELS)
    with caplog.at_level(logging.WARNING, logger="tugatagger"):
        TugaTagger("auto")
    messages = [r.getMessage() for r in caplog.records]
    assert len(messages) == len(PUBLISHED_DEFAULT_MODELS) == 4
    for (folder, _), message in zip(PUBLISHED_DEFAULT_MODELS, messages):
        assert folder in message and "offline" in message
