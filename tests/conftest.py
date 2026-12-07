import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import pytest

import tugatagger

PUBLISHED_DEFAULT_MODELS = list(tugatagger.DEFAULT_MODELS)


@pytest.fixture(autouse=True)
def no_download(monkeypatch):
    """A test that builds `auto` in this process must not download the published model. test_docs runs each example in a new process, which downloads it, so the printed output is what a user sees."""
    monkeypatch.setattr(tugatagger, "DEFAULT_MODELS", [])
